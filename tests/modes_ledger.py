"""Check routing snapshots and idle cancellation after a speculative rollback."""

import argparse
from contextlib import ExitStack
from pathlib import Path

from serving.driver import Mock
from serving.spec_device import REPLY
from tests import reactor as http
from tests import tp_reactor as tp
from tests.reactor_worker import child
from tests.spec_reactor import Device, check_events


def hints(port, pressure, count):
    fields = http.request_json(port, "GET", "/routing")
    assert fields[:3] == [1, 16, 99]
    assert fields[4:7] == [pressure, count, 0] and len(fields) == 7 + count, fields
    return fields[7:]


def check_retract(binary):
    with ExitStack() as stack:
        listener = tp.listener(stack)
        proc = stack.enter_context(child(
            binary, "--serve-spec", "0", str(listener.getsockname()[1]),
            "--route-epoch", "99", "--kv-events",
        ))
        link = stack.enter_context(listener.accept()[0])
        link.settimeout(http.TIMEOUT)
        d = Device(link, stack.enter_context(link.makefile("rb")))
        port = http.listen_port(proc.stdout)
        base = list(range(800, 816))
        prompt = base + ([88, 89, 90, 91, 92] * 3)[:14]
        with (http.generate(port, 1, base + [100], 1) as warm,
              http.generate(port, 2, prompt, 5) as stopped,
              http.generate(port, 3, prompt, 5) as peer):
            http.wait_metrics(port, waiting=2, inflight=1)
            hints(port, 3, 0)
            d.send(REPLY.pack(*d.batch()[1][2]))
            check_events(warm, 1, http.expected_tokens(base + [100], 1))
            batch = d.batch()
            a, n, _ = batch[2]
            b, m, response = batch[3]
            assert n == m == 4 and a.start == b.start == 16
            assert a.pages[0] == b.pages[0] and set(a.pages[1:]).isdisjoint(b.pages)
            expected = hints(port, 2, 1)
            http.wait_metrics(port, active=2, inflight=2, pinned=5, committed=5)
            d.send(REPLY.pack(2, a.ticket, 0, 5, 101, 102, 103, 104, 105))
            receipt = d.grant(a, 30)
            d.send(receipt)
            assert http.read_event(stopped) == {"id": 2, "token": 101}
            # One scrubbed page has become future allocation credit. The
            # live peer prevents dispatch of another launch for row 2.
            http.wait_metrics(port, active=2, inflight=1, pinned=4, committed=5)
            assert hints(port, 2, 1) == expected
            assert http.request_json(port, "DELETE", "/generate/2")["cancelled"]
            http.finish(stopped, 2, "cancelled")
            d.send(receipt)
            http.wait_metrics(port, active=1, inflight=1, pinned=3, committed=3, stale=1)
            assert hints(port, 1, 1) == expected
            assert http.request_json(port, "DELETE", "/generate/3")["cancelled"]
            http.finish(peer, 3, "cancelled")
            d.send(REPLY.pack(*response))
            scrub = d.grant(b, 16)
            http.wait_metrics(port, active=1, inflight=1, pinned=3, committed=3)
            d.send(scrub)
        http.wait_metrics(port, **http.IDLE, cancelled=2, terminals=3)
        assert hints(port, 0, 1) == expected
        assert http.request_json(port, "GET", "/cache") == [[0, base]]
        http.request_json(port, "POST", "/drain", status=202)
        assert proc.wait(timeout=http.TIMEOUT) == 0


def check_ranks(binary):
    with ExitStack() as stack:
        listeners = [tp.listener(stack), tp.listener(stack)]
        ports = [str(sock.getsockname()[1]) for sock in listeners]
        proc = stack.enter_context(child(
            binary, "--serve-tp2", "0", *ports, "--kv-events", "--route-epoch", "99",
        ))
        lanes = [tp.Lane(stack, sock, i, bytes([1]) * 16) for i, sock in enumerate(listeners)]
        for lane in lanes:
            lane.model = Mock(256, 16)
        port = http.listen_port(proc.stdout)
        prompt = list(range(32))
        with http.generate(port, 1, prompt, 1) as stream:
            rows = tp.batch(lanes)
            hints(port, 1, 0)
            tp.finish_plan(lanes, rows)
            check_events(stream, 1, http.expected_tokens(prompt, 1))
        http.wait_metrics(port, **http.IDLE, terminals=1)
        hints(port, 0, 2)
        http.request_json(port, "POST", "/drain", status=202)
        assert proc.wait(timeout=http.TIMEOUT) == 0


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    host = parser.parse_args().binary.resolve()
    check_retract(host)
    check_ranks(host)
    print("Speculative idle and in-flight retirement, shared prefix and TP2 routing snapshots passed")
