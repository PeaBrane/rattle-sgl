"""Hold eager PD tickets at each stage against two CPU checksum stores."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from tests.executor import executor_command
from tests.wire import REPLY
from tests.lane_proxy import PD_LANES, WIDTH, Relay
from tests.native_device import device_ports
from tests.reactor_worker import child
from tests.reactor import (
    IDLE, TIMEOUT, cancel, check_events, check_prefix_cache, expected_tokens,
    finish, generate, listen_port, listener, malformed_receipt, read_event, reject_receipt,
    request_json, start_process, wait_metrics,
)


class Lane(Relay):
    def __init__(self, *args):
        super().__init__(*args)
        self.pending = {}
        self.written = set()

    def batch(self, expected_count):
        assert not self.pending, self.name
        rows, replies, _, _ = self.exchange()
        assert len(rows) == expected_count, (expected_count, rows)
        for i, row in enumerate(rows):
            self.pending[row.ticket] = replies[i * REPLY.size:(i + 1) * REPLY.size]
            through = (row.start + len(row.tokens) + WIDTH - 1) // WIDTH
            self.written.update(row.pages[row.start // WIDTH:through])
        return rows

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
        if not full_page:
            assert row.tokens == issued.tokens, (row, issued)
        return row

    def complete(self, row):
        reply = self.pending.pop(row.ticket)
        self.link.sendall(reply)
        return reply

    def complete_batch(self, rows):
        replies = b"".join(self.pending.pop(row.ticket) for row in rows)
        sent = self.link.send(replies)
        assert sent == len(replies), (sent, len(replies))


def relay_lanes(stack, listeners):
    worker = stack.enter_context(child(*executor_command("mock", "pd")))
    targets = device_ports(worker, len(PD_LANES))
    return [Lane(stack, *args) for args in zip(listeners, targets, PD_LANES, strict=True)]


def check_chunk_and_decode(port, p, d, pd, dp):
    prompt = list(range(1000, 1143))
    outputs = expected_tokens(prompt, 3)
    with generate(port, 1, prompt, 3) as stream:
        first = p.forward(1, 0, prompt[:128])
        p.complete(first)
        copy = pd.transfer(first)
        check_prefix_cache(port, [])
        old = pd.complete(copy)

        tail = p.forward(1, 128, prompt[128:])
        assert tail.pages[:8] == first.pages
        p.complete(tail)
        copy = pd.transfer(tail)
        reject_receipt(port, pd.link, old)
        check_prefix_cache(port, prompt[:128])
        pd.complete(copy)
        assert read_event(stream) == {"id": 1, "token": outputs[0]}

        decode = d.forward(1, 143, outputs[:1])
        assert decode.pages == tail.pages
        d.complete(decode)
        reverse = dp.transfer(decode, full_page=True)
        check_prefix_cache(port, prompt[:128])
        dp.complete(reverse)
        assert read_event(stream) == {"id": 1, "token": outputs[1]}
        prefix = prompt + outputs[:1]
        check_prefix_cache(port, prefix)
        assert reverse.tokens == prefix[-WIDTH:], reverse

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
        reject_receipt(port, d.link, REPLY.pack(held.rid, held.ticket, 0, False))
        check_prefix_cache(port, prefix)

        cancel(port, 3, b)
        wait_metrics(port, cancelled=1, terminals=2, inflight=3, pinned=13, committed=14)
        malformed_receipt(port, pd.link, held, token=1, eos=0)
        check_prefix_cache(port, prefix)
        d.complete(decode)
        assert read_event(a) == {"id": 2, "token": expected[1]}
        finish(a, 2, "length")
        wait_metrics(port, active=2, inflight=2, pinned=12, committed=13)
        check_prefix_cache(port, prefix)

        late = pd.complete(held)
        wait_metrics(port, active=1, inflight=1, pinned=10, committed=10)
        p.complete(third)
        current = pd.transfer(third)
        reject_receipt(port, pd.link, late)
        check_prefix_cache(port, prefix)
        pd.complete(current)
        assert read_event(c) == {"id": 4, "token": expected_tokens(peer, 1)[0]}
        finish(c, 4, "length")
    final = wait_metrics(port, **IDLE, terminals=4, cancelled=1, stale=4, hits=432)
    check_prefix_cache(port, prefix)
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
            cancel(port, 8, waiting)
            wait_metrics(port, active=1, inflight=1, pinned=1, committed=1)
            check_prefix_cache(port, history[:144])
        pd.complete(held)
        check_events(owner, 7, expected_tokens([7000], 1))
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
        cancel(port, 5, stream)
        wait_metrics(port, active=1, inflight=1, pinned=1, committed=3, terminals=10, cancelled=3)
        malformed_receipt(port, dp.link, reverse, token=0, eos=1)
        check_prefix_cache(port, history[:144])
        dp.complete(reverse)


def run(binary):
    with ExitStack() as stack:
        listeners = [listener(stack) for _ in range(4)]
        ports = [str(sock.getsockname()[1]) for sock in listeners]
        process = start_process(stack, binary, "--serve-pd-eager", "0", *ports, "--kv-events")
        p, d, pd, dp = relay_lanes(stack, listeners)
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
    print("PD reactor passed, pre-drain metrics", json.dumps(idle, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    run(parser.parse_args().binary.resolve())
