"""Check receipt-driven lazy PD placement through the CPU mock device."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from time import sleep
from typing import NamedTuple

from serving import pd_device
from serving.compute_worker import REPLY
from tests import pd_lazy, pd_qwen, reactor
from tests.reactor_worker import child, sample


PREFIX = list(range(1000, 1064))
SEED = PREFIX + [1064]
SEED_LIMIT = 18
LOCAL = PREFIX + list(range(2000, 2016))
DECODE_ONLY = (SEED + reactor.expected_tokens(SEED, SEED_LIMIT))[:80]
CASES = {
    1: (SEED, SEED_LIMIT),
    2: (LOCAL, 3),
    3: (PREFIX + list(range(3000, 3008)), 3),
    # Either policy splits the long suffix. Its D→P receipt teaches the
    # adaptive policy the cost of pulling the seed's decode-only page.
    4: (LOCAL + list(range(4000, 4017)), 3),
    5: (DECODE_ONLY + list(range(5000, 5008)), 3),
}
STOP_ID = 6
STOP_PROMPT = list(range(6000, 6016))
REPLY_DELAY = 0.25


class Snapshot(NamedTuple):
    seq: int
    pressure: int
    edges: frozenset[tuple[int, int]]
    costs: tuple[int, ...]


def snapshot(port):
    fields = reactor.request_json(port, "GET", "/routing/v4")
    assert all(type(value) is int and value >= 0 for value in fields), fields
    (version, width, epoch, seq, pressure, gpu, cpu, domain,
     queue_us, prefill_page_us, restore_page_us, pull_page_us, pull_setup_us, *pairs) = fields
    assert (version, width, epoch, cpu, domain) == (4, pd_lazy.WIDTH, 1, 0, 0), fields
    assert seq > 0 and len(pairs) == 2 * gpu, fields
    edges = frozenset(zip(pairs[::2], pairs[1::2], strict=True))
    assert len(edges) == gpu, fields
    return Snapshot(seq, pressure, edges,
                    (queue_us, prefill_page_us, restore_page_us, pull_page_us, pull_setup_us))


def device(trace, gate_fd):
    accept_lane = pd_device._accept_lane
    with socket.socket(fileno=gate_fd) as gate, trace.open("w", encoding="utf-8") as log:
        gate.settimeout(reactor.TIMEOUT)

        class HoldPrefillReply:
            def __init__(self, link):
                self.link = link

            def __enter__(self):
                return self

            def __exit__(self, *details):
                return self.link.__exit__(*details)

            def __getattr__(self, name):
                return getattr(self.link, name)

            def sendall(self, frame):
                if len(frame) == REPLY.size:
                    rid, ticket, token, eos = REPLY.unpack(frame)
                    if rid == STOP_ID:
                        sleep(REPLY_DELAY)
                        self.link.sendall(REPLY.pack(rid, ticket - 1, token, eos))
                        gate.sendall(b"H")
                        assert gate.recv(1) == b"R", "missing Stop receipt release"
                self.link.sendall(frame)

        def hold_prefill(stack, listener, index):
            link, reader = accept_lane(stack, listener, index)
            return (HoldPrefillReply(link) if index == 0 else link), reader

        class TimedReply(pd_device._Trace):
            def record(self, lane, rows, started, marks):
                super().record(lane, rows, started, marks)
                row, = rows
                if lane == "decode" and row.rid == 2 and row.start == len(PREFIX):
                    sleep(REPLY_DELAY)

        pd_device._accept_lane = hold_prefill
        pd_device.serve("mock", TimedReply(log))


@contextmanager
def instance(binary, trace, adaptive):
    gate, worker_gate = socket.socketpair()
    with gate, worker_gate:
        gate.settimeout(reactor.TIMEOUT)
        fd = worker_gate.fileno()
        with child(sys.executable, "-B", "-m", "tests.adaptive_split", "_device", str(fd), trace,
                   pass_fds=(fd,)) as worker:
            worker_gate.close()
            ports = pd_qwen.device_ports(worker, 4)
            flags = ["--adaptive-routing"] if adaptive else []
            with child(binary, "--serve-pd", "0", *ports, "--route-epoch", "1", *flags) as host:
                port = reactor.listen_port(host.stdout)
                reactor.wait_metrics(port, **reactor.IDLE, terminals=0, cancelled=0, stale=0)
                yield port, gate
                assert reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}


def exercise(binary, trace, adaptive):
    with instance(binary, trace, adaptive) as (port, gate):
        initial = snapshot(port)
        assert initial.pressure == 0 and not initial.edges and not any(initial.costs), initial
        for rid, (prompt, limit) in CASES.items():
            with reactor.generate(port, rid, prompt, limit) as stream:
                reactor.check_events(stream, rid, reactor.expected_tokens(prompt, limit))
            reactor.wait_metrics(port, **reactor.IDLE, terminals=rid, stale=0)

        before = snapshot(port)
        assert before.seq > initial.seq and before.pressure == 0, before
        assert len(before.edges) == 7, before
        queue, prefill, restore, pull, setup = before.costs
        if adaptive:
            assert queue == setup == 0 and prefill > 0, before
            assert (restore, pull) == ((prefill + 1) // 2, (prefill + 3) // 4), before
        else:
            assert not any(before.costs), before
        reactor.wait_metrics(port, **reactor.IDLE, terminals=5, stale=0,
                             local_prefills=1 if adaptive else 3,
                             dp_pages=2 if adaptive else 1, pd_tokens=98 if adaptive else 82)

        with reactor.generate(port, STOP_ID, STOP_PROMPT, 1) as stream:
            assert gate.recv(1) == b"H", "missing held prefill receipt"
            # Observe the stale receipt while the valid row is still active.
            # Both the timing estimate and the KV reservation must survive.
            reactor.wait_metrics(port, active=1, inflight=1, pinned=1, committed=1,
                                 terminals=STOP_ID - 1, cancelled=0, stale=1)
            held = snapshot(port)
            assert held.seq > before.seq and held.pressure == 1, held
            assert (held.costs[0] > 0) == adaptive and held.costs[1:] == before.costs[1:], held
            reactor.cancel(port, STOP_ID, stream)
            reactor.wait_metrics(port, active=1, inflight=1, pinned=1, committed=1,
                                 terminals=STOP_ID, cancelled=1, stale=1)
            gate.sendall(b"R")
        reactor.wait_metrics(port, **reactor.IDLE, terminals=STOP_ID, cancelled=1, stale=1)
        after = snapshot(port)
        assert after.seq > held.seq and after.pressure == 0, after
        assert after.edges == before.edges and after.costs == before.costs, (before, after)
        assert sample(port, STOP_ID + 1, STOP_PROMPT, 3) == reactor.expected_tokens(STOP_PROMPT, 3)
        reactor.wait_metrics(port, **reactor.IDLE, terminals=STOP_ID + 1, cancelled=1, stale=1)
    return pd_lazy.lane_steps(trace)


def run(binary):
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        static = exercise(binary, directory / "static.jsonl", False)
        adaptive = exercise(binary, directory / "adaptive.jsonl", True)

    assert static[1] == adaptive[1] == [
        ("prefill", 0, 65), ("pd", 0, 65), *pd_lazy.decode_steps(65, SEED_LIMIT),
    ], (static, adaptive)
    assert static[2] == adaptive[2] == [
        ("decode", 64, 16), *pd_lazy.decode_steps(80, 3),
    ], (static, adaptive)
    assert static[3] == [("decode", 64, 8), *pd_lazy.decode_steps(72, 3)], static[3]
    assert adaptive[3] == [
        ("prefill", 64, 8), ("pd", 64, 8), *pd_lazy.decode_steps(72, 3),
    ], adaptive[3]
    assert static[4] == adaptive[4] == [
        ("dp", 64, 16), ("prefill", 80, 17), ("pd", 80, 17), *pd_lazy.decode_steps(97, 3),
    ], (static, adaptive)
    assert static[5] == [("decode", 80, 8), *pd_lazy.decode_steps(88, 3)], static[5]
    assert adaptive[5] == [
        ("dp", 64, 16), ("prefill", 80, 8), ("pd", 80, 8), *pd_lazy.decode_steps(88, 3),
    ], adaptive[5]
    assert static[STOP_ID] == adaptive[STOP_ID] == [("prefill", 0, 16)], (static, adaptive)
    assert static[STOP_ID + 1] == adaptive[STOP_ID + 1] == [
        ("prefill", 0, 16), ("pd", 0, 16), *pd_lazy.decode_steps(16, 3),
    ], (static, adaptive)
    print("Adaptive lazy PD passed local and split placement, v4 telemetry, Stop and stale fencing")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_device"]:
        _, _, fd, trace = sys.argv
        device(Path(trace), int(fd))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("binary", type=Path)
        run(parser.parse_args().binary.resolve())
