"""Private compute, spill and restore lanes for one Rattle HiCache host.

Rattle owns page validity and orders conflicting accesses across lanes until
quiescent replies. All three lanes and both stores share a single incarnation.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, suppress
from functools import partial
import json
from pathlib import Path
import socket
import struct
from threading import Lock
from time import monotonic_ns
from typing import NamedTuple
from uuid import uuid4

from .compute_worker import COUNT, REPLY, ProtocolError, _read_exact
from .driver import Mock
from .pd_device import _Gpu, _lane, _mock_forward, _span, _using


LANES = ("compute", "spill", "restore")
MAGIC = 0x48433101
PAGES, WIDTH, LIMIT, CPU_PAGES = 256, 16, 8, 512
CONFIG = struct.Struct("<IIIII")
COPY = struct.Struct("<QQII")


class _Copy(NamedTuple):
    rid: int
    ticket: int
    gpu: int
    cpu: int


def _read_copies(reader, count, restore):
    if not 0 < count <= LIMIT:
        raise ProtocolError("invalid copy batch count")
    rows = [_Copy(*entry) for entry in COPY.iter_unpack(_read_exact(reader, count * COPY.size))]
    if any(not r.rid or not r.ticket or r.gpu >= PAGES or r.cpu >= CPU_PAGES for r in rows):
        raise ProtocolError("invalid copy identity or page")
    if len({r.ticket for r in rows}) != count or len({r.rid for r in rows}) != count:
        raise ProtocolError("duplicate copy ticket or request")
    if len({r.gpu if restore else r.cpu for r in rows}) != count:
        raise ProtocolError("aliased copy destination")
    return rows


class _Copies:
    def __init__(self, pool):
        self.pool = pool
        if isinstance(pool, Mock):
            self.host = [[0] * WIDTH for _ in range(CPU_PAGES)]
            return
        import torch

        self.planes = [plane for layer in pool.model.layers for plane in layer.cache]
        kv = self.planes[0]
        self.host = torch.empty(
            (CPU_PAGES, len(self.planes), *kv.shape[1:]),
            dtype=kv.dtype, device="cpu", pin_memory=True,
        )
        self.spill = torch.cuda.Stream(device=pool.device)
        self.restore = torch.cuda.Stream(device=pool.device)

    def execute(self, rows, restore, marks):
        if isinstance(self.pool, Mock):
            for row in rows:
                gpu, cpu = self.pool.kv[row.gpu], self.host[row.cpu]
                if restore:
                    gpu[:] = cpu
                else:
                    cpu[:] = gpu
            return
        stream = self.restore if restore else self.spill
        with _using(stream):
            try:
                with _span(marks, self.pool, stream, "h2d" if restore else "d2h"):
                    for row in rows:
                        for plane, cpu in zip(self.planes, self.host[row.cpu], strict=True):
                            gpu = plane[row.gpu]
                            dst, src = (gpu, cpu) if restore else (cpu, gpu)
                            dst.copy_(src, non_blocking=True)
            finally:
                # A partial enqueue can leave DMA in flight even on exceptions.
                stream.synchronize()


class _Trace:
    """All CUDA intervals share the compute device origin and may include launch gaps."""

    def __init__(self, file):
        self.file = file
        self.lock = Lock()

    def record(self, lane, rows, started, marks):
        record = {
            "lane": lane,
            "host_start_ns": started,
            "host_end_ns": monotonic_ns(),
            "rows": [r._asdict() if isinstance(r, _Copy) else
                     dict(rid=r.rid, ticket=r.ticket, start=r.start, count=len(r.tokens))
                     for r in rows],
            "cuda": [pool.interval(stage, start, end) for pool, stage, start, end in marks],
        }
        with self.lock:
            print(json.dumps(record), file=self.file, flush=True)


def _copy_lane(connection, reader, lane, copies, trace):
    restore = lane == "restore"
    with connection, reader:
        while header := reader.read(COUNT.size):
            if len(header) != COUNT.size:
                raise ProtocolError("truncated copy batch count")
            rows = _read_copies(reader, COUNT.unpack(header)[0], restore)
            marks = [] if trace is not None else None
            started = monotonic_ns() if trace is not None else 0
            copies.execute(rows, restore, marks)
            if trace is not None:
                trace.record(lane, rows, started, marks)
            connection.sendall(b"".join(REPLY.pack(r.rid, r.ticket, 0, 0) for r in rows))


def serve(model: str, trace_file=None):
    with ExitStack() as stack:
        trace = _Trace(trace_file) if trace_file is not None else None
        listeners = [stack.enter_context(socket.socket()) for _ in LANES]
        for listener in listeners:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
        print("DEVICE", *(s.getsockname()[1] for s in listeners), flush=True)

        jobs = []
        ready = b"RDY3" + uuid4().bytes
        for i, (lane, listener) in enumerate(zip(LANES, listeners, strict=True)):
            if i:
                listener.settimeout(30)
            connection = stack.enter_context(listener.accept()[0])
            listener.close()
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            connection.settimeout(30)
            reader = stack.enter_context(connection.makefile("rb"))
            config = CONFIG.unpack(_read_exact(reader, CONFIG.size))
            if config != (MAGIC + i, PAGES, WIDTH, LIMIT, CPU_PAGES):
                raise ProtocolError("invalid HiCache lane or layout")
            connection.settimeout(None)
            if i == 0:
                layout = PAGES, WIDTH, LIMIT
                if model == "mock":
                    pool = Mock(PAGES, WIDTH)
                    forward = partial(_mock_forward, pool)
                else:
                    pool = _Gpu(model, 0, *layout, trace is not None)
                    forward = pool.forward
                copies = _Copies(pool)
                jobs.append((_lane, connection, reader, lane, layout, forward, trace))
            else:
                jobs.append((_copy_lane, connection, reader, lane, copies, trace))
            connection.sendall(ready)

        with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
            try:
                futures = [executor.submit(*job) for job in jobs]
                wait(futures, return_when=FIRST_COMPLETED)
            finally:
                # EOF or failure on any link retires the whole worker.
                for _, connection, *_ in jobs:
                    with suppress(OSError):
                        connection.shutdown(socket.SHUT_RDWR)
            for future in futures:
                future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="mock or a local Qwen3-0.6B model directory")
    parser.add_argument("--trace", type=Path, help="write batch timings as JSONL")
    args = parser.parse_args()
    try:
        if args.trace is None:
            serve(args.model)
            return
        with args.trace.open("w", encoding="utf-8") as trace:
            serve(args.model, trace)
    except (ProtocolError, OSError) as exc:
        parser.exit(1, f"HiCache device: {exc}\n")


if __name__ == "__main__":
    main()
