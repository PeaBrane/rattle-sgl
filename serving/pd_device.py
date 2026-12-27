"""Four private lanes for a single Rattle host and two independent KV pools.

Rattle orders all conflicting accesses across lanes and pins each descriptor
until its reply. A failed incarnation (including either pool) is discarded.
"""

import argparse
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, suppress
from functools import partial
import json
from pathlib import Path
import socket
from threading import Lock
from time import monotonic_ns
from uuid import uuid4

from .compute_worker import (
    CONFIG, COUNT, MAX_BATCH, MAX_CACHE_SLOTS, REPLY, ProtocolError, _read_batch, _read_exact,
)
from .driver import Mock, Row


LANES = ("prefill", "decode", "pd", "dp")
MAGIC = 0x50443101
EOS = frozenset({151643, 151645})


def _slots(rows: list[Row], width: int):
    for row in rows:
        for pos in range(row.start, row.start + len(row.tokens)):
            yield row.pages[pos // width] * width + pos % width


def _mock_forward(worker: Mock, rows, marks):
    return worker.forward(rows)


def _mock_copy(source: Mock, target: Mock, rows, marks):
    for slot in _slots(rows, source.width):
        page, offset = divmod(slot, source.width)
        target.kv[page][offset] = source.kv[page][offset]
    return [0] * len(rows)


@contextmanager
def _using(stream):
    import torch

    with torch.cuda.device(stream.device), torch.cuda.stream(stream), torch.inference_mode():
        yield


@contextmanager
def _span(marks, pool, stream, stage):
    if marks is None:
        yield
        return
    import torch

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    yield
    end.record(stream)
    marks.append((pool, stage, start, end))


def _qwen(model, pages, width, limit):
    from .qwen import Qwen

    worker = Qwen(model, pages, width)
    # Finish every possible graph capture before starting concurrent work.
    if pages * width >= 2:
        worker.forward([Row(1, 1, 0, [0] if width >= 2 else [0, 1], [100, 101])])
    for size in range(1, min(pages, limit) + 1):
        batch = [Row(i + 1, i + 1, 0, [i], [100]) for i in range(size)]
        worker.forward(batch)
        worker.forward(batch)
        if worker.decode[size].graph is None:
            raise RuntimeError("decode capture did not complete")
    return worker, tuple(plane for layer in worker.layers for plane in layer.cache)


class _Gpu:
    def __init__(self, model, device, pages, width, limit, tracing, factory=_qwen):
        import torch

        self.device = device
        self.width = width
        with torch.cuda.device(device), torch.inference_mode():
            self.model, self.page_planes = factory(model, pages, width, limit)
            self.stream = self.model.stream
            if self.stream.device != torch.device("cuda", device):
                raise ValueError("wrong GPU stream")
            if not isinstance(self.page_planes, tuple) or not self.page_planes:
                raise ValueError("expected a tuple of GPU page planes")
            first = self.page_planes[0]
            for plane in self.page_planes:
                if (plane.device != self.stream.device or plane.shape[:2] != (pages, width)
                        or plane.shape != first.shape or plane.dtype != first.dtype
                        or plane.ndim < 3 or not plane.is_contiguous()):
                    raise ValueError("incompatible GPU page plane")
            # The transfer view must alias the actual cache. MLA exposes one
            # packed plane per layer, never an iterable over its physical pages.
            self.planes = tuple(p.view(pages * width, *p.shape[2:]) for p in self.page_planes)
            if tracing:
                self.origin = torch.cuda.Event(enable_timing=True)
                self.origin.record(self.stream)
            self.stream.synchronize()

    def forward(self, rows, marks):
        with _using(self.stream):
            try:
                with _span(marks, self, self.stream, "forward"):
                    return self.model.forward(rows)
            finally:
                self.stream.synchronize()

    def interval(self, stage, begin, end):
        import torch

        with torch.cuda.device(self.device):
            return dict(device=self.device, stage=stage, start_ms=self.origin.elapsed_time(begin),
                        end_ms=self.origin.elapsed_time(end))


class _Transfer:
    """One gather/D2H stream and one H2D/scatter stream per direction."""

    def __init__(self, source: _Gpu, target: _Gpu):
        import torch

        src, dst = source.page_planes, target.page_planes
        if len(src) != len(dst) or src[0].shape != dst[0].shape or src[0].dtype != dst[0].dtype:
            raise ValueError("mismatched PD page layouts")
        self.source = source
        self.target = target
        self.send = torch.cuda.Stream(device=source.device)
        self.receive = torch.cuda.Stream(device=target.device)

    def __call__(self, rows, marks):
        import torch

        src, dst = self.source, self.target
        slots = list(_slots(rows, src.width))
        shape = (len(src.planes), len(slots), *src.planes[0].shape[1:])
        host = torch.empty(shape, dtype=src.planes[0].dtype, device="cpu", pin_memory=True)
        try:
            with _using(self.receive):
                received = torch.empty_like(host, device=self.receive.device)
                writes = torch.tensor(slots, device=self.receive.device, dtype=torch.long)
            with _using(self.send):
                packed = torch.empty_like(host, device=self.send.device)
                reads = torch.tensor(slots, device=self.send.device, dtype=torch.long)
                with _span(marks, src, self.send, "gather"):
                    for plane, buf in zip(src.planes, packed, strict=True):
                        torch.index_select(plane, 0, reads, out=buf)
                with _span(marks, src, self.send, "d2h"):
                    host.copy_(packed, non_blocking=True)
                sent = self.send.record_event()
            with _using(self.receive):
                self.receive.wait_event(sent)
                with _span(marks, dst, self.receive, "h2d"):
                    received.copy_(host, non_blocking=True)
                with _span(marks, dst, self.receive, "scatter"):
                    for plane, buf in zip(dst.planes, received, strict=True):
                        plane.index_copy_(0, writes, buf)
            return [0] * len(rows)
        finally:
            # Keep staging allocations live until both device users quiesce,
            # even if a launch, the cross-device wait or the first drain fails.
            try:
                self.send.synchronize()
            finally:
                self.receive.synchronize()


class _Trace:
    """CUDA event intervals share an origin only within one GPU.

    Forward and multi-kernel spans can include launch gaps. Use a profiler
    to attribute active kernel time. The H2D span excludes the D2H wait.
    """

    def __init__(self, file):
        self.file = file
        self.lock = Lock()

    def record(self, lane, rows, started, marks):
        finished = monotonic_ns()
        record = {
            "lane": lane,
            "rows": [dict(rid=r.rid, ticket=r.ticket, start=r.start, count=len(r.tokens))
                     for r in rows],
            "host_start_ns": started,
            "host_end_ns": finished,
            "cuda": [pool.interval(stage, begin, end) for pool, stage, begin, end in marks],
        }
        with self.lock:
            print(json.dumps(record), file=self.file, flush=True)


def _lane(connection, reader, lane, layout, execute, trace):
    pages, width, limit = layout
    with connection, reader:
        while header := reader.read(COUNT.size):
            if len(header) != COUNT.size:
                raise ProtocolError("truncated device batch count")
            count, = COUNT.unpack(header)
            if not 0 < count <= limit:
                raise ProtocolError("invalid device batch count")
            rows = _read_batch(reader, count, pages, width)
            if trace is None:
                tokens = execute(rows, None)
            else:
                marks = []
                started = monotonic_ns()
                tokens = execute(rows, marks)
                trace.record(lane, rows, started, marks)
            connection.sendall(b"".join(
                REPLY.pack(row.rid, row.ticket, token, int(token in EOS))
                for row, token in zip(rows, tokens, strict=True)
            ))


def _connect(stack, listener, index):
    if index:
        listener.settimeout(30)
    connection = stack.enter_context(listener.accept()[0])
    listener.close()
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    connection.settimeout(30)
    reader = stack.enter_context(connection.makefile("rb"))
    magic, pages, width, limit = CONFIG.unpack(_read_exact(reader, CONFIG.size))
    if magic != MAGIC + index:
        raise ProtocolError("invalid device lane magic")
    if not 0 < pages * width <= MAX_CACHE_SLOTS or not 0 < limit <= MAX_BATCH:
        raise ProtocolError("invalid device layout")
    connection.settimeout(None)
    return connection, reader, (pages, width, limit)


def serve(model: str, trace: _Trace | None = None, *, factory=_qwen):
    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.socket()) for _ in LANES]
        for listener in listeners:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
        print("DEVICE", *(s.getsockname()[1] for s in listeners), flush=True)

        pools = []
        ready = b"RDY3" + uuid4().bytes
        jobs = []
        layout = None
        for index, lane in enumerate(LANES):
            connection, reader, config = _connect(stack, listeners[index], index)
            if layout is not None and layout != config:
                raise ProtocolError("mismatched device layout")
            layout = config
            if index < 2:
                if model == "mock":
                    pool = Mock(*layout[:2])
                    execute = partial(_mock_forward, pool)
                else:
                    pool = _Gpu(model, index, *layout, trace is not None, factory)
                    execute = pool.forward
                pools.append(pool)
            else:
                src, dst = pools if index == 2 else reversed(pools)
                execute = partial(_mock_copy, src, dst) if model == "mock" else _Transfer(src, dst)
            jobs.append((connection, reader, lane, layout, execute, trace))
            connection.sendall(ready)

        with ThreadPoolExecutor(max_workers=len(LANES)) as executor:
            try:
                futures = [executor.submit(_lane, *job) for job in jobs]
                done, _ = wait(futures, return_when=FIRST_EXCEPTION)
                for future in done:
                    future.result()
            except BaseException:
                # Interrupt sibling reads before the executor waits for them.
                for connection, *_ in jobs:
                    with suppress(OSError):
                        connection.shutdown(socket.SHUT_RDWR)
                raise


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
            serve(args.model, _Trace(trace))
    except (ProtocolError, OSError) as exc:
        parser.exit(1, f"PD device: {exc}\n")


if __name__ == "__main__":
    main()
