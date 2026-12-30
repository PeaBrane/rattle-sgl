"""Exercise two outstanding batches on the Rattle host's SGL3 worker link."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from random import Random
import select
import struct

from tests.fixtures.driver import PageChecksums, Row
from tests import native_device, reactor
from tests.reactor_worker import child


class Pipeline(reactor.Worker):
    def __init__(self, link, reader):
        self.link = link
        self.reader = reader
        magic, self.pages, self.width, self.limit = self.unpack("4I")
        assert magic == 0x53474C33, hex(magic)
        assert (self.pages, self.width, self.limit) == (256, 16, 8)
        self.checksums = PageChecksums(self.pages, self.width)
        self.tickets = set()
        self.pending = {}
        link.sendall(b"RDY2")

    def batch(self):
        count, bucket = self.unpack("II")
        assert 0 < count <= self.limit, count
        rows = {}
        for _ in range(count):
            rid, ticket, start, pages, size = self.unpack("QQIII")
            assert rid not in self.pending and ticket > 0 and ticket not in self.tickets, (rid, ticket)
            assert 0 < pages <= self.pages and 0 < size <= 128 and start + size <= pages * self.width
            table = list(self.unpack(f"{pages}I"))
            assert len(set(table)) == pages and max(table) < self.pages, table
            tokens = list(self.unpack(f"{size}I"))
            slots = self.unpack(f"{size}I")
            expected = tuple(table[i // self.width] * self.width + i % self.width
                             for i in range(start, start + size))
            assert slots == expected, (rid, slots, expected)
            # Only full pages behind both write cursors may be shared.
            for other in self.pending.values():
                assert set(table[start // self.width:]).isdisjoint(other.pages), (rid, table, other)
                writes = other.pages[other.start // self.width:]
                assert set(writes).isdisjoint(table), (rid, table, other)
            self.tickets.add(ticket)
            self.pending[rid] = rows[rid] = Row(rid, ticket, start, table, tokens)
        expected = count if all(len(r.tokens) == 1 for r in rows.values()) else 0
        assert bucket == expected, (bucket, rows)
        return rows

    def complete(self, row, *, eos=False):
        assert self.pending[row.rid] == row
        del self.pending[row.rid]
        return super().complete(row, eos=eos)

    def cold(self, prompts):
        rows = self.batch()
        assert rows.keys() == prompts.keys(), rows
        for rid, row in rows.items():
            assert row.start == 0 and row.tokens == prompts[rid], row
        return rows

    def blocked(self):
        # Called after a stale receipt has been counted, so the reactor has
        # serviced both the queued HTTP requests and the worker link.
        assert not select.select([self.link], [], [], 0)[0], "third batch escaped the two-batch limit"


def exercise(port, worker):
    prompt = list(range(1000, 1033))
    with ExitStack() as streams:
        def submit(rid, tokens, limit=1):
            return streams.enter_context(reactor.generate(port, rid, tokens, limit))

        stopped = submit(1, prompt, 32)
        held = worker.cold({1: prompt})[1]
        second = submit(2, [202])
        fast = worker.cold({2: [202]})[2]
        reactor.wait_metrics(port, active=2, inflight=2, pinned=4, committed=5)

        third, fourth = submit(3, [303]), submit(4, [404])
        before = reactor.wait_metrics(port, inflight=2, terminals=0, stale=0)
        assert before["active"] + before["waiting"] == 4, before
        reactor.cancel(port, 1, stopped)
        reactor.wait_metrics(port, **dict(before, cancelled=1, terminals=1))
        reactor.request_json(port, "DELETE", "/generate/1", status=404)
        with reactor.generate(port, 1, [303], 1, status=409):
            pass
        reactor.malformed_receipt(port, worker.link, held, token=99, eos=2)
        reactor.reject_receipt(port, worker.link, struct.pack("<QQII", held.rid, fast.ticket, 99, 0))
        worker.blocked()

        # The newer batch can finish and refill while the cancelled one
        # still owns three physical pages and a fourth reserved for decode.
        previous = worker.complete(fast)
        reactor.check_events(second, 2, reactor.expected_tokens([202], 1))
        pair = worker.cold({3: [303], 4: [404]})
        reactor.wait_metrics(port, inflight=3, pinned=5, committed=6)
        replacement, peer = submit(5, prompt, 3), submit(6, [606])
        duplicate = worker.complete(pair[4])
        reactor.check_events(fourth, 4, reactor.expected_tokens([404], 1))
        reactor.wait_metrics(port, inflight=2, terminals=3)
        reactor.reject_receipt(port, worker.link, previous)
        reactor.reject_receipt(port, worker.link, duplicate)
        worker.blocked()

        worker.complete(pair[3])
        reactor.check_events(third, 3, reactor.expected_tokens([303], 1))
        mixed = worker.cold({5: prompt, 6: [606]})
        reactor.wait_metrics(port, inflight=3, pinned=7, committed=8, hits=0, terminals=4)
        late = worker.complete(held)
        reactor.wait_metrics(port, inflight=2, pinned=4, committed=4, terminals=4)
        assert reactor.request_json(port, "GET", "/cache") == []
        reactor.reject_receipt(port, worker.link, late)
        worker.complete(mixed[6])
        reactor.check_events(peer, 6, reactor.expected_tokens([606], 1))
        expected = reactor.expected_tokens(prompt, 3)
        reactor.complete_stream(worker, replacement, mixed[5], expected, len(prompt))

    reactor.wait_metrics(port, **reactor.IDLE, cancelled=1, terminals=6, stale=5, hits=0)
    reactor.check_prefix_cache(port, prompt)
    # Acknowledged pages can now back two independent read-only histories.
    # Replaying the prefill receipt must not consume the same row's decode.
    fork = prompt[:32] + [2222]
    with reactor.generate(port, 9, prompt, 3) as warm, reactor.generate(port, 10, fork, 1) as reader:
        row = worker.batch()[9]
        other = worker.batch()[10]
        assert (row.start, row.tokens) == (32, prompt[32:]), row
        assert (other.start, other.tokens) == (32, fork[32:]), other
        assert row.pages[:2] == other.pages[:2] == mixed[5].pages[:2]
        reactor.wait_metrics(port, inflight=2, pinned=4, committed=4, hits=64)
        previous = worker.complete(row)
        assert reactor.read_event(warm) == {"id": 9, "token": expected[0]}
        decode = worker.batch()[9]
        assert (decode.start, decode.tokens) == (len(prompt), expected[:1]), decode
        reactor.reject_receipt(port, worker.link, previous)
        reactor.cancel(port, 10, reader)
        reactor.complete_stream(worker, warm, decode, expected[1:], len(prompt) + 1)
        reactor.wait_metrics(port, inflight=1, pinned=3, committed=3, terminals=8)
        worker.complete(other)
    return reactor.wait_metrics(port, **reactor.IDLE, terminals=8, cancelled=2, stale=6,
                                hits=64, max_batch=2)


def check_queued_fork(port, worker, before):
    prompt = list(range(2000, 2129))
    fork = prompt[:128] + [2999]
    with ExitStack() as streams:
        source = streams.enter_context(reactor.generate(port, 11, prompt, 1))
        chunk = worker.cold({11: prompt[:128]})[11]
        peer = streams.enter_context(reactor.generate(port, 12, [2323], 1))
        held = worker.cold({12: [2323]})[12]
        reader = streams.enter_context(reactor.generate(port, 13, fork, 1))
        # Admitting the fork now would lock in a cold lookup. The first
        # chunk publishes eight pages before the source request finishes.
        reactor.wait_metrics(port, active=2, waiting=1, inflight=2, pinned=9, committed=10,
                             hits=before["hits"])
        worker.complete(chunk)
        rows = worker.batch()
        assert rows.keys() == {11, 13}, rows
        for rid, tokens in ((11, prompt), (13, fork)):
            row = rows[rid]
            assert (row.start, row.tokens) == (128, tokens[128:]), row
            assert row.pages[:-1] == chunk.pages, row
        reactor.wait_metrics(port, waiting=0, inflight=3, pinned=11, committed=11,
                             hits=before["hits"] + 128, terminals=before["terminals"])
        for row, stream, tokens in ((rows[13], reader, fork), (rows[11], source, prompt),
                                    (held, peer, [2323])):
            worker.complete(row)
            reactor.check_events(stream, row.rid, reactor.expected_tokens(tokens, 1))
    return reactor.wait_metrics(port, **reactor.IDLE, hits=before["hits"] + 128,
                                terminals=before["terminals"] + 3, stale=before["stale"])


def run(binary):
    with ExitStack() as stack:
        listener = reactor.listener(stack)
        target = str(listener.getsockname()[1])
        host = reactor.start_process(stack, binary, "--serve-pipeline", "0", target,
                                     "--kv-events", "--route-epoch", "1")
        worker = Pipeline(*reactor.accept_lane(stack, listener))
        port = reactor.listen_port(host.stdout)
        stats = exercise(port, worker)
        stats = check_queued_fork(port, worker, stats)
        reactor.check_drain(port, worker, host, stats["terminals"])
        assert not worker.pending
    return stats


def fork_waves(seed):
    rng = Random(seed)
    root = [rng.randrange(2000, 30000) for _ in range(129)]
    # First publish a page finished by decode. Later forks cross the page
    # and chunk boundaries, some following the generated history exactly.
    history = root + reactor.expected_tokens(root, 15)
    yield [(root, 16)]
    for width in (2, 8, 4, 8):
        cuts = [15, 16, 17, 127, 128, 129, 143, 144]
        rng.shuffle(cuts)
        yield [(history[:cut] + [rng.randrange(30000, 40000)], rng.choice((1, 8, 16, 17)))
               for cut in cuts[:width]]


def differential(port, mode, stats):
    rid = stats["terminals"]
    for seed in (13, 191):
        for wave, requests in enumerate(fork_waves(seed)):
            before = stats["hits"]
            try:
                with ExitStack() as stack:
                    pending = []
                    for prompt, limit in requests:
                        rid += 1
                        stream = stack.enter_context(reactor.generate(port, rid, prompt, limit))
                        pending.append((stream, rid, reactor.expected_tokens(prompt, limit)))
                    for stream, request, expected in reversed(pending):
                        reactor.check_events(stream, request, expected)
                stats = reactor.wait_metrics(port, **reactor.IDLE, terminals=rid, cancelled=0, stale=0)
                if wave:
                    assert stats["hits"] - before >= sum((len(p) - 1) // 16 * 16 for p, _ in requests)
            except Exception as error:
                raise AssertionError(f"{mode} seed={seed} wave={wave} rid={rid}") from error
    return stats


def run_executor(binary, executor, mode):
    flag = "--serve-pipeline" if mode == "pipeline" else "--serve"
    with child(executor, "--model", "mock", "--mode", mode) as device:
        target = reactor.listen_port(device.stdout, b"DEVICE")
        with child(binary, flag, "0", str(target), "--kv-events") as host:
            port = reactor.listen_port(host.stdout)
            stats = differential(port, mode, native_device.check_prefix(port, mode))
            reactor.request_json(port, "POST", "/drain", status=202)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--executor", type=Path)
    args = parser.parse_args()
    host = args.binary.resolve()
    report = {"faults": run(host)}
    if args.executor:
        for mode in ("compute", "pipeline"):
            report[mode] = run_executor(host, args.executor.resolve(), mode)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
