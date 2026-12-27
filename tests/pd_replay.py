"""Record a live split worker and replay identical batches on fresh reference pools."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import select
import socket
import sys
from threading import Event

from serving.compute_worker import CONFIG, COUNT, REPLY, ROW, _read_exact
from serving.pd_device import LANES, MAGIC
from tests import reactor
from tests.native_device import device_ports
from tests.reactor_worker import child


def connect(stack, port, config):
    link = stack.enter_context(socket.create_connection((reactor.HOST, port), timeout=500))
    link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    replies = stack.enter_context(link.makefile("rb"))
    link.sendall(config)
    ready = _read_exact(replies, 20)
    assert ready[:4] == b"RDY3", ready
    return link, replies, ready


def capture(listener, port, lane, configs, tape, stop):
    while not select.select([listener], [], [], 0.1)[0]:
        if stop.is_set():
            return
    with ExitStack() as stack:
        host = stack.enter_context(listener.accept()[0])
        host.settimeout(500)
        reader = stack.enter_context(host.makefile("rb"))
        config = _read_exact(reader, CONFIG.size)
        magic, pages, width, limit = CONFIG.unpack(config)
        assert magic == MAGIC + lane and 0 < pages * width <= 1 << 18 and 0 < limit <= 8
        worker, replies, ready = connect(stack, port, config)
        configs[lane] = config.hex()
        host.sendall(ready)
        while prefix := reader.read(COUNT.size):
            count, = COUNT.unpack(prefix)
            assert 0 < count <= limit
            frame = bytearray(prefix)
            identities = []
            for _ in range(count):
                header = _read_exact(reader, ROW.size)
                rid, ticket, start, n, length = ROW.unpack(header)
                assert 0 < n <= pages and 0 < length <= n * width - start
                frame.extend(header)
                frame.extend(_read_exact(reader, (n + length) * COUNT.size))
                identities.append((rid, ticket))
            worker.sendall(frame)
            reply = _read_exact(replies, count * REPLY.size)
            assert [row[:2] for row in REPLY.iter_unpack(reply)] == identities
            # Before the host can issue a dependent launch, this receipt is on
            # the tape. Concurrent disjoint grants may finish in either order.
            tape.append((lane, frame.hex(), reply.hex()))
            host.sendall(reply)


@contextmanager
def record(ports, report):
    stop = Event()
    configs = report["configs"] = [None] * len(LANES)
    tape = report["batches"] = []
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=len(LANES)) as pool:
        jobs = []
        for lane, port in enumerate(ports):
            listener = stack.enter_context(socket.socket())
            listener.bind((reactor.HOST, 0))
            listener.listen(1)
            listener.settimeout(500)
            jobs.append(pool.submit(capture, listener, port, lane, configs, tape, stop))
            ports[lane] = listener.getsockname()[1]
        try:
            yield
        finally:
            # Unblock accept on lanes the host never reached during startup.
            stop.set()
    for job in jobs:
        job.result()
    assert {lane for lane, _, _ in tape} == set(range(len(LANES)))


def replay(model, report):
    """Fail on any differing identity, token, EOS bit or transfer reply."""
    with child(sys.executable, "-B", "-m", "serving.pd_device", "--model", model) as proc:
        ports = device_ports(proc, len(LANES))
        with ExitStack() as stack:
            links = [connect(stack, port, bytes.fromhex(config))
                     for port, config in zip(ports, report["configs"], strict=True)]
            assert len({identity for _, _, identity in links}) == 1
            for index, (lane, frame, expected) in enumerate(report["batches"]):
                link, reader, _ = links[lane]
                link.sendall(bytes.fromhex(frame))
                actual = _read_exact(reader, len(expected) // 2)
                assert actual.hex() == expected, (index, LANES[lane], expected, actual.hex())
