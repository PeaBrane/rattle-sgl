"""Two independent checksum stores drive the native --serve-tp2 control plane."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import socket
import struct
import subprocess

from serving.compute_worker import CONFIG, _read_batch, _read_exact
from serving.driver import Mock
from tests.reactor import (
    HOST, IDLE, TIMEOUT, expected_tokens, finish, generate, listen_port, read_event,
    request_json, wait_metrics,
)

HEADER = struct.Struct("<QII")
PACKET = struct.Struct("<QQQII")
PREPARE, READY, PERMIT, DONE, FINISH, RELEASE = 0, 1, 2, 3, 5, 6
COMMIT, ABORT = 1, 2
PAGES, WIDTH, LIMIT = 256, 16, 8


class Lane:
    def __init__(self, stack, listener, rank, incarnation, timeout=TIMEOUT):
        self.rank = rank
        self.seq = 0
        self.link = stack.enter_context(listener.accept()[0])
        self.link.settimeout(timeout)
        self.link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.reader = stack.enter_context(self.link.makefile("rb"))
        config = CONFIG.unpack(_read_exact(self.reader, CONFIG.size))
        assert config == (0x54503200 + rank, PAGES, WIDTH, LIMIT), config
        self.link.sendall(b"RDY3" + incarnation)

    def prepare(self):
        self.seq += 1
        seq, op, count = HEADER.unpack(_read_exact(self.reader, HEADER.size))
        assert (seq, op) == (self.seq, PREPARE) and 0 < count <= LIMIT, (seq, op, count)
        return _read_batch(self.reader, count, PAGES, WIDTH)

    def command(self):
        seq, op, arg = HEADER.unpack(_read_exact(self.reader, HEADER.size))
        assert seq == self.seq, (seq, self.seq)
        return op, arg

    def event(self, op, arg, *, quiet=True):
        packet = PACKET.pack(self.seq, 0, arg, op, self.rank * 2 + quiet)
        self.link.sendall(packet)
        return packet

    def reply(self, row, token, *, eos=False):
        packet = PACKET.pack(self.seq, row.rid, row.ticket, token, self.rank * 2 + eos)
        self.link.sendall(packet)
        return packet


def listener(stack, timeout=TIMEOUT):
    sock = stack.enter_context(socket.socket())
    sock.bind((HOST, 0))
    sock.listen(1)
    sock.settimeout(timeout)
    return sock


def start(stack, binary, ports):
    proc = subprocess.Popen(
        [binary, "--serve-tp2", "0", *map(str, ports), "--kv-events"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
    )
    stack.callback(proc.stdout.close)
    stack.callback(proc.stderr.close)

    def cleanup():
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=TIMEOUT)

    stack.callback(cleanup)
    return proc


@contextmanager
def team(binary, *, mixed=False):
    with ExitStack() as stack:
        listeners = [listener(stack), listener(stack)]
        proc = start(stack, binary, [sock.getsockname()[1] for sock in listeners])
        lanes = [Lane(stack, sock, i, bytes([1 + int(mixed and i)]) * 16)
                 for i, sock in enumerate(listeners)]
        for lane in lanes:
            lane.model = Mock(PAGES, WIDTH)
        yield proc, lanes


def batch(lanes):
    leader, follower = (lane.prepare() for lane in lanes)
    assert leader == follower, (leader, follower)
    return leader


def command(lanes, op, arg):
    for lane in lanes:
        actual = lane.command()
        assert actual == (op, arg), (actual, op, arg)


def reject(port, lane, packet):
    before = request_json(port, "GET", "/metrics")
    lane.link.sendall(packet)
    after = wait_metrics(port, stale=before["stale"] + 1)
    assert after == {**before, "stale": before["stale"] + 1}, (before, after)


def finish_plan(lanes, rows, *, diverge=False):
    for lane in lanes:
        lane.event(READY, 2)
    for i in range(2):
        command(lanes, PERMIT, i)
        if i == 1:
            results = [lane.model.forward(rows) for lane in lanes]
        for lane in lanes:
            lane.event(DONE, i)
    command(lanes, FINISH, COMMIT)
    for lane, tokens in zip(lanes, results, strict=True):
        for row, token in zip(rows, tokens, strict=True):
            lane.reply(row, token + int(diverge and lane.rank == 1))
        lane.event(RELEASE, COMMIT)


def check_abort(port, lanes):
    a, b = lanes
    for rid in (1, 2):
        with generate(port, rid, list(range(128)), 4) as stream:
            row, = batch(lanes)
            assert row.rid == rid and row.start == 0
            b.event(READY, 3)
            if rid == 2:
                a.event(READY, 3)
                command(lanes, PERMIT, 0)
                a.model.forward([row])
                a.event(DONE, 0)
            assert request_json(port, "DELETE", f"/generate/{rid}") == {"cancelled": True}
            finish(stream, rid, "cancelled")
            wait_metrics(port, active=1, pinned=8, committed=9, inflight=1, terminals=rid)
            if rid == 1:
                # Wait for the last READY, then abort without a first launch.
                a.event(READY, 3)
            else:
                # During an ordinal a quiet peer is mandatory even on cancellation.
                reject(port, b, PACKET.pack(b.seq, 0, 0, DONE, 2))
                reject(port, b, PACKET.pack(b.seq, 0, 1, DONE, 3))
                b.model.forward([row])
                b.event(DONE, 0)
            command(lanes, FINISH, ABORT)
            release = a.event(RELEASE, ABORT)
            reject(port, a, release)
            wait_metrics(port, active=1, pinned=8, committed=9, inflight=1, terminals=rid)
            assert request_json(port, "GET", "/cache") == []
            b.event(RELEASE, ABORT)
            wait_metrics(port, **IDLE, terminals=rid)
    return release


def check_commit(port, lanes, old):
    a, b = lanes
    prompt = list(range(1000, 1147))
    expected = expected_tokens(prompt, 2)
    with generate(port, 3, prompt, 2) as stream:
        first, = batch(lanes)
        assert first.tokens == prompt[:128] and first.start == 0
        reject(port, a, old)
        reject(port, b, PACKET.pack(b.seq, 0, 0, DONE, 3))
        ready = a.event(READY, 2)
        reject(port, a, ready)
        reject(port, b, ready)
        b.event(READY, 2)
        command(lanes, PERMIT, 0)
        done = a.event(DONE, 0)
        reject(port, a, done)
        reject(port, b, PACKET.pack(b.seq, 0, 1, DONE, 3))
        reject(port, b, PACKET.pack(b.seq, 0, 0, DONE, 2))
        reject(port, a, PACKET.pack(a.seq, 0, COMMIT, RELEASE, 1))
        b.event(DONE, 0)
        command(lanes, PERMIT, 1)
        reject(port, a, done)
        results = [lane.model.forward([first]) for lane in lanes]
        b.event(DONE, 1)
        a.event(DONE, 1)
        command(lanes, FINISH, COMMIT)
        reject(port, b, PACKET.pack(b.seq, 0, COMMIT, RELEASE, 3))
        reject(port, a, PACKET.pack(a.seq, first.rid, first.ticket + 1, 77, 0))
        for token in (131072, 151936):
            for lane in lanes:
                reject(port, lane, PACKET.pack(lane.seq, first.rid, first.ticket, token,
                                               lane.rank * 2 + int(token == 131072)))
        for lane, (token,) in zip(lanes, results, strict=True):
            receipt = lane.reply(first, token)
            reject(port, lane, receipt)
        release = a.event(RELEASE, COMMIT)
        reject(port, a, release)
        reject(port, b, PACKET.pack(b.seq, 0, COMMIT, RELEASE, 2))
        wait_metrics(port, active=1, pinned=8, inflight=1, terminals=2)
        assert request_json(port, "GET", "/cache") == []
        b.event(RELEASE, COMMIT)
        tail, = batch(lanes)
        assert tail.start == 128 and tail.tokens == prompt[128:] and tail.pages[:8] == first.pages
        reject(port, b, receipt)
        finish_plan(lanes, [tail])
        assert read_event(stream) == {"id": 3, "token": expected[0]}
        decode, = batch(lanes)
        assert decode.start == 147 and decode.tokens == expected[:1]
        finish_plan(lanes, [decode])
        assert read_event(stream) == {"id": 3, "token": expected[1]}
        finish(stream, 3, "length")
    wait_metrics(port, **IDLE, terminals=3, hits=0)
    return prompt[:144], tail.pages[:9]


def check_mixed(port, lanes, prefix, shared):
    # Hold a blocker to force the next two requests into one batch.
    with generate(port, 4, [555], 1) as blocker:
        rows = batch(lanes)
        with generate(port, 5, prefix + [51] * 16, 1) as stopped, \
             generate(port, 6, prefix + [62], 1) as live:
            wait_metrics(port, active=1, waiting=2, inflight=1)
            finish_plan(lanes, rows)
            assert read_event(blocker) == {"id": 4, "token": expected_tokens([555], 1)[0]}
            finish(blocker, 4, "length")
            rows = batch(lanes)
            assert [r.rid for r in rows] == [5, 6]
            assert all(r.start == 144 and r.pages[:9] == shared for r in rows)
            assert rows[0].pages[-1] != rows[1].pages[-1]
            for lane in lanes:
                lane.event(READY, 2)
            command(lanes, PERMIT, 0)
            request_json(port, "DELETE", "/generate/5")
            finish(stopped, 5, "cancelled")
            wait_metrics(port, active=2, pinned=11, inflight=2, terminals=5, hits=288)
            for lane in lanes:
                lane.event(DONE, 0)
            command(lanes, PERMIT, 1)
            results = [lane.model.forward(rows) for lane in lanes]
            for lane in lanes:
                lane.event(DONE, 1)
            command(lanes, FINISH, COMMIT)
            for lane, tokens in zip(lanes, results, strict=True):
                for i in (1, 0):
                    lane.reply(rows[i], tokens[i])
            last = lanes[1].event(RELEASE, COMMIT)
            reject(port, lanes[1], last)
            wait_metrics(port, active=2, pinned=11, inflight=2, terminals=5)
            lanes[0].event(RELEASE, COMMIT)
            assert read_event(live) == {"id": 6, "token": expected_tokens(prefix + [62], 1)[0]}
            finish(live, 6, "length")
    assert len(request_json(port, "GET", "/cache")) == 9, "cancelled suffix published"
    return wait_metrics(port, **IDLE, hits=288, max_batch=2, terminals=6, cancelled=3)


def check_drain(port, lanes):
    with generate(port, 7, [7] * 16, 1) as stream:
        row, = batch(lanes)
        for lane in lanes:
            lane.event(READY, 1)
        command(lanes, PERMIT, 0)
        results = [lane.model.forward([row]) for lane in lanes]
        for lane in lanes:
            lane.event(DONE, 0)
        command(lanes, FINISH, COMMIT)
        for lane, (token,) in zip(lanes, results, strict=True):
            lane.reply(row, token)
        lanes[0].event(RELEASE, COMMIT)
        request_json(port, "POST", "/drain", status=202)
        request_json(port, "DELETE", "/generate/7")
        finish(stream, 7, "cancelled")
        wait_metrics(port, active=1, pinned=1, inflight=1, terminals=7, cancelled=4)
        assert len(request_json(port, "GET", "/cache")) == 9
        lanes[1].event(RELEASE, COMMIT)


def run(binary):
    with team(binary, mixed=True) as (proc, lanes):
        assert proc.wait(timeout=TIMEOUT) != 0 and proc.stdout.read() == b""
        assert b"mixed worker incarnations" in proc.stderr.read()
    with team(binary) as (proc, lanes):
        port = listen_port(proc.stdout)
        with generate(port, 99, [81], 1) as stream:
            finish_plan(lanes, batch(lanes), diverge=True)
            assert proc.wait(timeout=TIMEOUT) != 0
            assert b"rank output disagreement" in proc.stderr.read()
            assert stream.read(1) == b"", "divergence published output"
    with team(binary) as (proc, lanes):
        port = listen_port(proc.stdout)
        with generate(port, 1, [131072], 1, status=400) as rejected:
            assert json.load(rejected) == {}
        old = check_abort(port, lanes)
        prefix, shared = check_commit(port, lanes, old)
        final = check_mixed(port, lanes, prefix, shared)
        check_drain(port, lanes)
        assert proc.wait(timeout=TIMEOUT) == 0, proc.stderr.read()
        for lane in lanes:
            assert lane.reader.read(1) == b"", "unexpected extra rank command"
    print("TP2 reactor passed, pre-drain metrics", json.dumps(final, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    run(parser.parse_args().binary.resolve())
