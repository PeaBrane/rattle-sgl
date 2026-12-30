"""Observe split and tier frames and delay selected native executor receipts."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import combinations
import json
import select
import socket
from struct import Struct
from threading import Event, Lock
from time import monotonic_ns
from typing import NamedTuple

from tests import reactor
from tests.executor import executor_command
from tests.wire import CONFIG, COUNT, REPLY, _read_batch, _read_exact
from tests.native_device import device_ports
from tests.reactor_worker import child

PD_LANES = ("prefill", "decode", "pd", "dp")
PD_MAGIC = 0x50443101
TIER_LANES = ("compute", "spill", "restore")
TIER_CONFIG = Struct("<IIIII")
COPY = Struct("<QQII")
PAGES, WIDTH, LIMIT, CPU_PAGES = 256, 16, 8, 512


class Copy(NamedTuple):
    rid: int
    ticket: int
    gpu: int
    cpu: int


class Relay:
    """Forward each original batch once, then let the test control reply delivery."""

    def __init__(self, stack, listener, target, name):
        self.name = name
        self.link, self.reader = reactor.accept_lane(stack, listener)
        self.device = stack.enter_context(socket.create_connection((reactor.HOST, target), reactor.TIMEOUT))
        self.device.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.replies = stack.enter_context(self.device.makefile("rb"))
        if name in PD_LANES:
            config = CONFIG.pack(PD_MAGIC + PD_LANES.index(name), PAGES, WIDTH, LIMIT)
        else:
            config = TIER_CONFIG.pack(0x48433101 + TIER_LANES.index(name), PAGES, WIDTH, LIMIT, CPU_PAGES)
        received = _read_exact(self.reader, len(config))
        assert received == config, name
        self.device.sendall(received)
        ready = _read_exact(self.replies, 20)
        assert ready[:4] == b"RDY3", ready
        self.link.sendall(ready)
        self.frame = bytearray()

    def read(self, size):
        chunk = _read_exact(self.reader, size)
        self.frame.extend(chunk)
        return chunk

    def exchange(self):
        prefix = self.reader.read(COUNT.size)
        if not prefix:
            return None
        count, = COUNT.unpack(prefix)
        assert 0 < count <= LIMIT, count
        self.frame[:] = prefix
        if self.name in ("spill", "restore"):
            rows = [Copy(*entry) for entry in COPY.iter_unpack(self.read(count * COPY.size))]
        else:
            rows = _read_batch(self, count, PAGES, WIDTH)
        start = monotonic_ns()
        self.device.sendall(self.frame)
        reply = _read_exact(self.replies, count * REPLY.size)
        end = monotonic_ns()
        for row, (rid, ticket, token, eos) in zip(rows, REPLY.iter_unpack(reply), strict=True):
            assert (rid, ticket) == (row.rid, row.ticket), row
            if self.name in ("pd", "dp", "spill", "restore"):
                assert token == eos == 0, row
        return rows, reply, start, end


class Hold:
    def __init__(self):
        self.held = Event()
        self.release = Event()

    def pause(self):
        self.held.set()
        assert self.release.wait(30), "missing receipt release"

    def wait(self):
        assert self.held.wait(30), "missing held receipt"


@contextmanager
def traced(mode, trace, before_reply):
    names = {"pd": PD_LANES, "tier": TIER_LANES}[mode]
    stop = Event()
    lock = Lock()

    def capture(listener, target, name):
        while not select.select([listener], [], [], 0.1)[0]:
            if stop.is_set():
                return
        with ExitStack() as stack:
            lane = Relay(stack, listener, target, name)
            while batch := lane.exchange():
                rows, reply, start, end = batch
                entries = [r._asdict() if isinstance(r, Copy) else
                           dict(rid=r.rid, ticket=r.ticket, start=r.start, count=len(r.tokens))
                           for r in rows]
                record = dict(lane=name, rows=entries, host_start_ns=start, host_end_ns=end)
                with lock:
                    print(json.dumps(record), file=log, flush=True)
                before_reply(lane, rows, reply)
                lane.link.sendall(reply)

    with child(*executor_command("mock", mode)) as process, ExitStack() as stack:
        targets = device_ports(process, len(names))
        listeners = [reactor.listener(stack) for _ in targets]
        log = stack.enter_context(trace.open("w", encoding="utf-8"))
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            jobs = [pool.submit(capture, *args) for args in zip(listeners, targets, names, strict=True)]
            try:
                yield [str(sock.getsockname()[1]) for sock in listeners]
            finally:
                stop.set()
        for job in jobs:
            job.result()


def overlap(batches, lanes):
    """Round-trip intervals at the proxy, excluding deliberate reply delays."""
    pairs = {}
    for batch in batches:
        assert batch["lane"] in lanes and batch["rows"], batch
        assert batch["host_start_ns"] <= batch["host_end_ns"], batch
    for (i, a), (j, b) in combinations(enumerate(batches, 1), 2):
        shared = min(a["host_end_ns"], b["host_end_ns"]) - max(a["host_start_ns"], b["host_start_ns"])
        if shared <= 0 or a["lane"] == b["lane"]:
            continue
        key = " + ".join(sorted((a["lane"], b["lane"])))
        pair = pairs.setdefault(key, dict(count=0, max_ms=0))
        pair["count"] += 1
        if shared / 1e6 > pair["max_ms"]:
            pair.update(max_ms=shared / 1e6, trace_lines=[i, j])
    return {"host": pairs}
