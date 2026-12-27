"""Exercise lazy PD residency and late cancellation with the real split mock worker."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

from serving import pd_device
from tests import pd_qwen, reactor
from tests.reactor_worker import child, sample


EAGER = "--serve-pd-eager"
LAZY = "--serve-pd"
WIDTH = pd_qwen.WIDTH
CANCEL_RID = 5
RECOVERY_RID = 6
PRESSURE_OWNER = 8
PRESSURE_RID = 9


def device(trace, gate_fd):
    with socket.socket(fileno=gate_fd) as gate, trace.open("w", encoding="utf-8") as log:
        gate.settimeout(reactor.TIMEOUT)

        class HeldReply(pd_device._Trace):
            def record(self, lane, rows, started, marks):
                super().record(lane, rows, started, marks)
                if any((lane, row.rid) in (("dp", CANCEL_RID), ("decode", PRESSURE_OWNER)) for row in rows):
                    # The operation has run but the worker has not acknowledged it.
                    gate.sendall(b"H")
                    assert gate.recv(1) == b"R", "missing receipt release"

        pd_device.serve("mock", HeldReply(log))


@contextmanager
def instance(binary, mode, trace):
    gate, worker_gate = socket.socketpair()
    with gate, worker_gate:
        gate.settimeout(reactor.TIMEOUT)
        fd = worker_gate.fileno()
        with child(sys.executable, "-B", "-m", "tests.pd_lazy", "_device", str(fd), trace,
                   pass_fds=(fd,)) as worker:
            worker_gate.close()
            ports = pd_qwen.device_ports(worker, 4)
            with child(binary, mode, "0", *ports, "--kv-events") as host:
                port = reactor.listen_port(host.stdout)
                reactor.wait_metrics(port, **reactor.IDLE, terminals=0, hits=0, stale=0)
                yield port, gate
                assert reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}


def recover_backfill(port, gate, prompt, limit, prefix):
    expected = reactor.expected_tokens(prompt, limit)
    pins = len(prefix) // WIDTH
    demand = (len(prompt) + limit - 2) // WIDTH + 1
    with reactor.generate(port, CANCEL_RID, prompt, limit) as stream:
        assert gate.recv(1) == b"H", "missing issued backfill"
        held = reactor.wait_metrics(port, active=1, waiting=0, inflight=1, terminals=4,
                                    pinned=pins, committed=demand)
        with reactor.generate(port, RECOVERY_RID, prompt, limit) as waiting:
            # The waiter shares the prefix pins and reserves its own suffix.
            # Until the borrower drains it must not receive a competing grant.
            committed = 2 * demand - pins
            reactor.wait_metrics(port, active=2, waiting=0, inflight=1, terminals=4,
                                 pinned=pins, committed=committed, hits=held["hits"] + len(prefix))
            reactor.cancel(port, CANCEL_RID, stream)
            reactor.wait_metrics(port, active=2, waiting=0, inflight=1, terminals=5, cancelled=1,
                                 pinned=pins, committed=committed)
            reactor.check_prefix_cache(port, prefix)
            gate.sendall(b"R")
            reactor.check_events(waiting, RECOVERY_RID, expected)
    reactor.wait_metrics(port, **reactor.IDLE, terminals=6, cancelled=1, stale=0)
    with reactor.generate(port, CANCEL_RID, prompt, 1, status=409):
        pass
    return expected


def check_pressure(port, gate, history):
    peer = list(range(8000, 8015))
    expected = reactor.expected_tokens(peer, 2)
    with reactor.generate(port, PRESSURE_OWNER, peer, 2) as stream:
        assert reactor.read_event(stream) == {"id": PRESSURE_OWNER, "token": expected[0]}
        assert gate.recv(1) == b"H", "missing issued peer decode"
        reactor.wait_metrics(port, active=1, inflight=1, terminals=7)
        # The short append would fit on D while idle. With D busy, the
        # backfill and prompt extension must complete independently on P.
        short = history + [9000]
        assert sample(port, PRESSURE_RID, short, 1) == reactor.expected_tokens(short, 1)
        reactor.wait_metrics(port, active=1, inflight=1, terminals=8)
        gate.sendall(b"R")
        reactor.check_events(stream, PRESSURE_OWNER, expected[1:])
    reactor.wait_metrics(port, **reactor.IDLE, terminals=9, cancelled=1, stale=0)


def lane_steps(trace):
    steps = defaultdict(list)
    tickets, frontier = set(), defaultdict(int)
    for line in trace.read_text(encoding="utf-8").splitlines():
        batch = json.loads(line)
        assert not batch["cuda"], batch
        row, = batch["rows"]
        rid, ticket = row["rid"], row["ticket"]
        assert ticket > frontier[rid] and ticket not in tickets, row
        frontier[rid] = ticket
        tickets.add(ticket)
        steps[rid].append((batch["lane"], row["start"], row["count"]))
    return dict(steps)


def decode_steps(start, limit):
    return [("decode", pos, 1) for pos in range(start, start + limit - 1)]


def workload():
    seed = list(range(1000, 1157))
    history = seed + reactor.expected_tokens(seed, 23)
    long = history + list(range(5000, 5169))
    long_history = long + reactor.expected_tokens(long, 8)
    return {
        1: (seed, 23),
        2: (history[:176], 1),
        3: (history + [4200], 3),
        4: (long, 8),
        RECOVERY_RID: (long_history + list(range(6000, 6021)), 8),
        7: (history[:160] + list(range(7000, 7021)), 3),
    }


def exercise(binary, mode, cases, trace):
    observed = {}
    with instance(binary, mode, trace) as (port, gate):
        terminals = 0
        cancelled = 0
        for rid, (prompt, limit) in cases.items():
            if mode == LAZY and rid == RECOVERY_RID:
                long, _ = cases[4]
                observed[rid] = recover_backfill(port, gate, prompt, limit, (long + observed[4])[:352])
                terminals += 2
                cancelled += 1
                continue
            observed[rid] = sample(port, rid, prompt, limit)
            terminals += 1
            reactor.wait_metrics(port, **reactor.IDLE, terminals=terminals, cancelled=cancelled, stale=0)
            if rid == 1:
                reactor.check_prefix_cache(port, (prompt + observed[rid])[:176])
        if mode == LAZY and RECOVERY_RID in observed:
            check_pressure(port, gate, cases[RECOVERY_RID][0] + observed[RECOVERY_RID])
    return observed, lane_steps(trace)


def check_lanes(lazy, eager, cold):
    seed_prefill = [("prefill", 0, 128), ("pd", 0, 128), ("prefill", 128, 29), ("pd", 128, 29)]
    assert lazy[1] == seed_prefill + decode_steps(157, 23), lazy[1]
    assert [step for step in eager[1] if step[0] == "dp"] == [("dp", 144, 16), ("dp", 160, 16)], eager[1]
    # A page-aligned prompt still needs its last token for the first prediction.
    assert lazy[2] == [("decode", 160, 16)], lazy[2]
    assert lazy[3] == [("decode", 176, 5)] + decode_steps(181, 3), lazy[3]
    assert lazy[4] == [
        ("dp", 144, 16), ("dp", 160, 16),
        ("prefill", 176, 128), ("pd", 176, 128), ("prefill", 304, 45), ("pd", 304, 45),
        *decode_steps(349, 8),
    ], lazy[4]
    assert lazy[CANCEL_RID] == [("dp", 336, 16)], lazy[CANCEL_RID]
    assert lazy[RECOVERY_RID] == [
        ("dp", 336, 16), ("prefill", 352, 26), ("pd", 352, 26), *decode_steps(378, 8),
    ], lazy[RECOVERY_RID]
    # Read from the end of the first backfilled page on P without another copy.
    assert lazy[7] == [("prefill", 160, 21), ("pd", 160, 21)] + decode_steps(181, 3), lazy[7]
    assert lazy[PRESSURE_OWNER] == [("prefill", 0, 15), ("pd", 0, 15), ("decode", 15, 1)], lazy[PRESSURE_OWNER]
    assert lazy[PRESSURE_RID] == [("dp", 368, 16), ("prefill", 384, 3), ("pd", 384, 3)], lazy[PRESSURE_RID]
    assert cold[4] == [
        ("prefill", 0, 128), ("pd", 0, 128), ("prefill", 128, 128), ("pd", 128, 128),
        ("prefill", 256, 93), ("pd", 256, 93), *decode_steps(349, 8),
    ], cold[4]


def run(binary):
    cases = workload()
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        lazy, lazy_steps = exercise(binary, LAZY, cases, directory / "lazy.jsonl")
        eager, eager_steps = exercise(binary, EAGER, cases, directory / "eager.jsonl")
        cold, cold_steps = exercise(binary, LAZY, {4: cases[4]}, directory / "cold.jsonl")
    expected = {rid: reactor.expected_tokens(prompt, limit) for rid, (prompt, limit) in cases.items()}
    assert lazy == eager == expected, (lazy, eager, expected)
    assert cold == {4: expected[4]}, cold
    check_lanes(lazy_steps, eager_steps, cold_steps)
    print("Lazy PD passed parity, local append, contested backfill cancellation, recovery and decode pressure")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_device"]:
        _, _, fd, trace = sys.argv
        device(Path(trace), int(fd))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--binary", required=True, type=Path)
        run(parser.parse_args().binary.resolve())
