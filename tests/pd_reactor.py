"""Hold real --serve-pd tickets at each stage against two CPU checksum stores."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import subprocess

from serving.compute_worker import CONFIG, COUNT, REPLY, _read_batch
from serving.driver import Mock, Row
from serving.pd_device import _mock_copy
from tests.reactor import (
    HOST, IDLE, TIMEOUT, expected_tokens, finish, generate, listen_port, read_event,
    malformed_receipt, request_json, wait_metrics,
)


PAGES, WIDTH, LIMIT = 256, 16, 8


class Lane:
    def __init__(self, stack, listener, magic, source, destination=None):
        link, _ = listener.accept()
        self.link = stack.enter_context(link)
        link.settimeout(TIMEOUT)
        self.reader = stack.enter_context(link.makefile("rb"))
        config = CONFIG.unpack(self.reader.read(CONFIG.size))
        assert config == (magic, PAGES, WIDTH, LIMIT), config
        self.source = source
        self.destination = destination
        link.sendall(b"RDY3" + bytes([1]) * 16)

    def batch(self, expected_count):
        count, = COUNT.unpack(self.reader.read(COUNT.size))
        assert count == expected_count, (expected_count, count)
        return _read_batch(self.reader, count, PAGES, WIDTH)

    def receive(self, rid, start, length):
        row, = self.batch(1)
        assert (row.rid, row.start, len(row.tokens)) == (rid, start, length), row
        return row

    def forward(self, rid, start, tokens):
        row = self.receive(rid, start, len(tokens))
        assert row.tokens == tokens, row
        return row

    def transfer(self, issued, *, full_page=False):
        start = issued.start
        end = start + len(issued.tokens)
        if full_page:
            assert end % WIDTH == 0
            start = end - WIDTH
        row = self.receive(issued.rid, start, end - start)
        assert row.pages == issued.pages, (row, issued)
        return row

    def _reply(self, row):
        if self.destination is None:
            token, = self.source.forward([row])
        else:
            token = 0
            for pos in range(row.start, row.start + len(row.tokens)):
                index, offset = divmod(pos, WIDTH)
                page = row.pages[index]
                self.destination.kv[page][offset] = self.source.kv[page][offset]
        return REPLY.pack(row.rid, row.ticket, token, False)

    def complete(self, row):
        reply = self._reply(row)
        self.link.sendall(reply)
        return reply

    def complete_batch(self, rows):
        replies = b"".join(self._reply(row) for row in rows)
        sent = self.link.send(replies)
        assert sent == len(replies), (sent, len(replies))


def check_mock_copy():
    pages, width = 8, 4
    prefill, decode = Mock(pages, width), Mock(pages, width)
    prefill.kv = [[100 + page * width + slot for slot in range(width)] for page in range(pages)]
    decode.kv = [[-100 - page * width - slot for slot in range(width)] for page in range(pages)]
    copies = (
        (prefill, decode, [Row(1, 1, 2, [6, 2, 7, 3], [0] * 9),
                           Row(2, 2, 5, [0, 4], [0] * 2)],
         {6: range(2, 4), 2: range(4), 7: range(3), 4: range(1, 3)}),
        (decode, prefill, [Row(3, 3, 1, [3, 6, 1], [0] * 10),
                           Row(4, 4, 8, [2, 7, 0, 5], [0])],
         {3: range(1, 4), 6: range(4), 1: range(3), 0: (0,)}),
    )
    for source, target, rows, copied in copies:
        source_before = [page.copy() for page in source.kv]
        expected = [page.copy() for page in target.kv]
        for page, slots in copied.items():
            for slot in slots:
                expected[page][slot] = source_before[page][slot]
        assert _mock_copy(source, target, rows, None) == [0, 0]
        assert source.kv == source_before
        assert target.kv == expected, (target.kv, expected)


def stale(port, lane, reply):
    before = request_json(port, "GET", "/metrics")
    lane.link.sendall(reply)
    after = wait_metrics(port, stale=before["stale"] + 1)
    assert after == {**before, "stale": before["stale"] + 1}, (before, after)


def check_cache(port, prefix):
    edges = request_json(port, "GET", "/cache")
    assert edges == [[i, prefix[i * WIDTH:(i + 1) * WIDTH]]
                     for i in range(len(prefix) // WIDTH)], edges


def check_chunk_and_decode(port, p, d, pd, dp):
    prompt = list(range(1000, 1143))
    outputs = expected_tokens(prompt, 3)
    with generate(port, 1, prompt, 3) as stream:
        first = p.forward(1, 0, prompt[:128])
        p.complete(first)
        copy = pd.transfer(first)
        check_cache(port, [])
        old = pd.complete(copy)

        tail = p.forward(1, 128, prompt[128:])
        assert tail.pages[:8] == first.pages
        p.complete(tail)
        copy = pd.transfer(tail)
        stale(port, pd, old)
        check_cache(port, prompt[:128])
        pd.complete(copy)
        assert read_event(stream) == {"id": 1, "token": outputs[0]}

        decode = d.forward(1, 143, outputs[:1])
        assert decode.pages == tail.pages
        d.complete(decode)
        reverse = dp.transfer(decode, full_page=True)
        check_cache(port, prompt[:128])
        dp.complete(reverse)
        assert read_event(stream) == {"id": 1, "token": outputs[1]}
        prefix = prompt + outputs[:1]
        check_cache(port, prefix)
        state = 17
        for pos, token in enumerate(prefix):
            state = (state * 257 + token) % 65521
            page = reverse.pages[pos // WIDTH]
            assert p.source.kv[page][pos % WIDTH] == d.source.kv[page][pos % WIDTH] == state

        last = d.forward(1, 144, outputs[1:2])
        d.complete(last)
        assert read_event(stream) == {"id": 1, "token": outputs[2]}
        finish(stream, 1, "length")
    wait_metrics(port, **IDLE, terminals=1, stale=1, hits=0)
    return prompt + outputs, reverse.pages


def check_overlap(port, p, d, pd, history, shared):
    prefix = history[:144]
    append = history + [3200]
    fork = prefix + list(range(4000, 4017))
    peer = prefix + [5000]
    expected = expected_tokens(append, 2)
    with generate(port, 2, append, 2) as a, ExitStack() as streams:
        first = p.forward(2, 144, append[144:])
        p.complete(first)
        pd.complete(pd.transfer(first))
        assert read_event(a) == {"id": 2, "token": expected[0]}
        decode = d.forward(2, len(append), expected[:1])

        b = streams.enter_context(generate(port, 3, fork, 32))
        second = p.forward(3, 144, fork[144:])
        p.complete(second)
        held = pd.transfer(second)
        c = streams.enter_context(generate(port, 4, peer, 1))
        third = p.forward(4, 144, peer[144:])

        # D, P->D and P all outstanding. Only the immutable prefix may alias.
        rows = (decode, held, third)
        assert all(row.pages[:9] == shared for row in rows), rows
        suffix = [page for row in rows for page in row.pages[9:]]
        assert len(set(suffix)) == len(suffix), rows
        wait_metrics(port, active=3, inflight=3, waiting=0, hits=432, pinned=13, committed=14)
        stale(port, d, REPLY.pack(held.rid, held.ticket, 0, False))
        check_cache(port, prefix)

        assert request_json(port, "DELETE", "/generate/3") == {"cancelled": True}
        finish(b, 3, "cancelled")
        wait_metrics(port, cancelled=1, terminals=2, inflight=3, pinned=13, committed=14)
        malformed_receipt(port, pd.link, held, token=1, eos=0)
        check_cache(port, prefix)
        d.complete(decode)
        assert read_event(a) == {"id": 2, "token": expected[1]}
        finish(a, 2, "length")
        wait_metrics(port, active=2, inflight=2, pinned=12, committed=13)
        check_cache(port, prefix)

        late = pd.complete(held)
        wait_metrics(port, active=1, inflight=1, pinned=10, committed=10)
        p.complete(third)
        current = pd.transfer(third)
        stale(port, pd, late)
        check_cache(port, prefix)
        pd.complete(current)
        assert read_event(c) == {"id": 4, "token": expected_tokens(peer, 1)[0]}
        finish(c, 4, "length")
    final = wait_metrics(port, **IDLE, terminals=4, cancelled=1, stale=4, hits=432)
    check_cache(port, prefix)
    return final


def check_queued_copy(port, p, pd, history):
    # A queued transfer has no physical user. Stop must withdraw it even
    # while another request owns the copy lane, without disturbing that pin.
    with generate(port, 7, [7000], 1) as owner:
        first = p.forward(7, 0, [7000])
        p.complete(first)
        held = pd.transfer(first)
        prompt = list(range(7100, 7116))
        with generate(port, 8, prompt, 1) as waiting:
            other = p.forward(8, 0, prompt)
            p.complete(other)
            wait_metrics(port, active=2, inflight=1, pinned=2, committed=2)
            assert request_json(port, "DELETE", "/generate/8") == {"cancelled": True}
            finish(waiting, 8, "cancelled")
            wait_metrics(port, active=1, inflight=1, pinned=1, committed=1)
            check_cache(port, history[:144])
        pd.complete(held)
        assert read_event(owner) == {"id": 7, "token": expected_tokens([7000], 1)[0]}
        finish(owner, 7, "length")
    return wait_metrics(port, **IDLE, terminals=6, cancelled=2)


def check_copy_coalescing(port, p, pd):
    blocker_prompt = [8100]
    prompts = {10: [8200, 8201], 11: [8300, 8301, 8302]}
    with generate(port, 9, blocker_prompt, 1) as blocker, ExitStack() as streams:
        held = p.forward(9, 0, blocker_prompt)
        peers = {rid: streams.enter_context(generate(port, rid, prompt, 1))
                 for rid, prompt in prompts.items()}
        wait_metrics(port, active=3, waiting=0, inflight=1, terminals=6)
        p.complete(held)
        prefill = p.batch(2)
        assert {row.rid: (row.start, row.tokens) for row in prefill} == {
            rid: (0, prompt) for rid, prompt in prompts.items()
        }, prefill

        pd.complete(pd.transfer(held))
        assert read_event(blocker) == {"id": 9, "token": expected_tokens(blocker_prompt, 1)[0]}
        finish(blocker, 9, "length")

        # PD is idle and both P replies arrive in one write. Dispatching after
        # consuming only one reply would issue a singleton copy batch here.
        p.complete_batch(prefill)
        copies = pd.batch(2)
        assert {row.rid: (row.start, row.pages, row.tokens) for row in copies} == {
            row.rid: (row.start, row.pages, row.tokens) for row in prefill
        }, (prefill, copies)
        wait_metrics(port, active=2, waiting=0, inflight=2, terminals=7)
        pd.complete_batch(copies)
        for rid, stream in peers.items():
            assert read_event(stream) == {"id": rid, "token": expected_tokens(prompts[rid], 1)[0]}
            finish(stream, rid, "length")
    return wait_metrics(port, **IDLE, terminals=9, cancelled=2, stale=4, max_batch=2)


def check_drain(port, p, d, pd, dp, history):
    prompt = list(range(6000, 6015))
    expected = expected_tokens(prompt, 1)
    with generate(port, 5, prompt, 32) as stream:
        first = p.forward(5, 0, prompt)
        p.complete(first)
        pd.complete(pd.transfer(first))
        assert read_event(stream) == {"id": 5, "token": expected[0]}
        decode = d.forward(5, 15, expected)
        d.complete(decode)
        reverse = dp.transfer(decode, full_page=True)
        assert request_json(port, "POST", "/drain", status=202) == {"draining": True}
        with generate(port, 6, [9], 1, status=503):
            pass
        assert request_json(port, "DELETE", "/generate/5") == {"cancelled": True}
        finish(stream, 5, "cancelled")
        wait_metrics(port, active=1, inflight=1, pinned=1, committed=3, terminals=10, cancelled=3)
        malformed_receipt(port, dp.link, reverse, token=0, eos=1)
        check_cache(port, history[:144])
        dp.complete(reverse)


def run(binary):
    check_mock_copy()
    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.socket()) for _ in range(4)]
        for listener in listeners:
            listener.bind((HOST, 0))
            listener.listen(1)
            listener.settimeout(TIMEOUT)
        ports = [str(listener.getsockname()[1]) for listener in listeners]
        process = subprocess.Popen(
            [binary, "--serve-pd", "0", *ports, "--kv-events"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, bufsize=0,
        )
        try:
            prefill, decode = Mock(PAGES, WIDTH), Mock(PAGES, WIDTH)
            p = Lane(stack, listeners[0], 0x50443101, prefill)
            d = Lane(stack, listeners[1], 0x50443102, decode)
            pd = Lane(stack, listeners[2], 0x50443103, prefill, decode)
            dp = Lane(stack, listeners[3], 0x50443104, decode, prefill)
            port = listen_port(process.stdout)
            wait_metrics(port, **IDLE, terminals=0, cancelled=0, stale=0)
            history, shared = check_chunk_and_decode(port, p, d, pd, dp)
            check_overlap(port, p, d, pd, history, shared)
            check_queued_copy(port, p, pd, history)
            idle = check_copy_coalescing(port, p, pd)
            check_drain(port, p, d, pd, dp, history)
            assert process.wait(timeout=TIMEOUT) == 0, process.returncode
            for lane in (p, d, pd, dp):
                assert lane.reader.read(1) == b"", "unexpected extra device work"
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=TIMEOUT)
            process.stdout.close()
    print("PD reactor passed, pre-drain metrics", json.dumps(idle, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    run(parser.parse_args().binary.resolve())
