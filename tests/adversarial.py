"""Exercise the serving executable with a causal, paged fake worker."""

import argparse
import random
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import product

from tests.fixtures.driver import Driver, Row


@dataclass
class Request:
    prompt: list[int]
    limit: int
    deadline: int
    ready: int = 0
    output: list[int] = field(default_factory=list)
    cancelled: bool = False
    charged: int = 0

    def work_left(self) -> int:
        return len(self.prompt) + self.limit - 1 - self.ready

    def demand(self, width: int) -> int:
        return (len(self.prompt) + self.limit - 2) // width + 1


class History:
    def __init__(self, driver: Driver, pages: int, width: int, batch: int, chunk: int,
                 *, backfill=False, work_budget=None):
        self.backfill = backfill
        self.work_budget = work_budget
        self.bypasses = 0
        self.driver = driver
        self.pages, self.width, self.batch, self.chunk = pages, width, batch, chunk
        self.live: dict[int, Request] = {}
        self.done: dict[int, list[int]] = {}
        self.kv: dict[tuple[int, int], list[int]] = {}
        self.flight: list[Row] = []
        self.log: list[str] = []
        self.issued = self.rounds = self.hits = 0

    def submit(self, prompt: list[int], limit: int = 1, *, reuse: int | None = None) -> int:
        if reuse is None:
            self.issued += 1
            rid = self.issued
        else:
            rid = reuse
            del self.done[rid]
        self.log.append(f"submit {rid} {prompt} {limit}")
        accepted = self.driver.submit(rid, prompt.copy(), limit)
        if len(self.live) == 128 or len(prompt) + limit - 1 > self.pages * self.width:
            assert not accepted, "admitted an impossible request"
            return rid
        assert accepted, "valid request rejected"
        # Even serial service at just one input token per round suffices.
        ahead = sum(req.work_left() for req in self.live.values())
        deadline = self.rounds + ahead + len(prompt) + limit - 1
        self.live[rid] = Request(prompt, limit, deadline)
        return rid

    def cancel(self, rid: int):
        self.log.append(f"cancel {rid}")
        cancelled = self.driver.cancel(rid)
        duplicate = self.driver.cancel(rid)
        assert cancelled and not duplicate, "cancel must succeed exactly once"
        if any(row.rid == rid for row in self.flight):
            self.live[rid].cancelled = True
        else:
            del self.live[rid]
        self.check_pool()

    def check_pool(self):
        stats = self.driver.stats()
        self.log.append(f"stats {stats}")
        pinned, cached = stats["pinned"], stats["cached"]
        occupied = self.pages - stats["free"]
        # A pinned page can also be cached. Idle pages must be free or cached.
        assert 0 <= pinned <= occupied <= self.pages
        assert 0 <= cached <= occupied <= pinned + cached
        used = {page for row in self.flight for page in self.used_pages(row)}
        assert len(used) <= pinned, "released a page before worker completion"
        # Unwritten tails still need private storage up to the last decode input.
        future = sum(
            self.live[row.rid].demand(self.width) - len(self.used_pages(row))
            for row in self.flight
        )
        assert pinned <= stats["committed"] <= self.pages
        if self.flight:
            assert stats["committed"] == len(used) + future, "wrong future reservation"
        active = len(self.flight) or sum(r.ready > 0 for r in self.live.values())
        assert stats["active"] == active
        assert stats["waiting"] == len(self.live) - active
        assert stats["hits"] == self.hits
        if not active:
            assert stats["committed"] == 0

    def used_pages(self, row: Row) -> list[int]:
        needed = (row.start + len(row.tokens) + self.width - 1) // self.width
        return row.pages[:needed]

    def check_admissions(self, rows: list[Row]):
        issued = {row.rid for row in rows}
        assert len(issued) == len(rows)
        assert {rid for rid, r in self.live.items() if r.ready} <= issued
        waiting = [rid for rid, r in self.live.items() if not r.ready]
        entering = [row for row in rows if not self.live[row.rid].ready]
        n = len(entering)
        if {row.rid for row in entering} == set(waiting[:n]):
            return
        assert (self.backfill or self.work_budget) and 0 < n < len(waiting), "FIFO"
        gap = next(i for i, row in enumerate(entering) if row.rid != waiting[i])
        bypasses = entering[gap:]
        assert [row.rid for row in bypasses] == waiting[gap + 1:n + 1], "skipped successor"
        head = self.live[waiting[gap]]
        for row in bypasses:
            cost = self.live[row.rid].work_left()
            head.charged += cost if self.work_budget else 1
            assert head.charged <= (self.work_budget or 1), "bypass budget refreshed"
            head.deadline += cost - row.start
            self.bypasses += 1
        # Reconstruct the commitment without the bypass from distinct
        # physical pages and unallocated tails, independently of pool stats.
        other = [row for row in rows if row not in bypasses]
        pins = {page for row in other for page in self.used_pages(row)}
        tails = sum(self.live[row.rid].demand(self.width) - len(self.used_pages(row)) for row in other)
        assert len(pins) + tails + head.demand(self.width) > self.pages, "bypassed a cold fit"

    def plan(self) -> list[Row]:
        assert self.live and not self.flight
        self.rounds += 1
        self.flight = rows = self.driver.plan()
        self.log.append(f"round {self.rounds} {rows}")
        assert rows, "no work with outstanding requests and no pending completion"
        assert len(rows) <= self.batch
        self.check_admissions(rows)
        readers, writers = set(), set()
        for row in rows:
            req = self.live[row.rid]
            assert row.ticket > 0
            if req.ready:
                assert row.start == req.ready, "replayed or skipped work"
            else:
                assert 0 <= row.start < len(req.prompt) and row.start % self.width == 0
                self.hits += row.start
            context = req.prompt + req.output
            end = row.start + len(row.tokens)
            assert 0 < len(row.tokens) <= self.chunk
            assert row.tokens == context[row.start:end], "wrong worker input"
            pages = self.used_pages(row)
            assert len(pages) * self.width >= end and len(set(pages)) == len(pages)
            assert all(0 <= p < self.pages for p in pages)
            # A partial page stays private even if peers want identical tokens.
            for i, page in enumerate(pages):
                assert page not in writers, "aliased writable page"
                if (i + 1) * self.width <= row.start:
                    readers.add(page)
                else:
                    assert page not in readers, "writing a shared prefix"
                    writers.add(page)
            for pos in range(row.start):
                cell = (pages[pos // self.width], pos % self.width)
                assert self.kv.get(cell) == context[: pos + 1], f"bad KV read {cell}"
        self.check_pool()
        return rows

    def replay_stale(self, old: Row):
        snapshot = self.driver.stats()
        events = self.driver.complete([old], [99])
        self.log.append(f"replay {old} {events}")
        assert len(events) == 1
        event = events[0]
        assert (event.rid, event.token, event.finished, event.reason) == (
            old.rid, None, False, "stale"
        )
        assert self.driver.stats() == snapshot, "stale result changed current state"

    def complete(self, *, eos: int | None = None):
        assert self.flight
        results = []
        for row in self.flight:
            req = self.live[row.rid]
            context = req.prompt + req.output
            end = row.start + len(row.tokens)
            # Store the entire causal context, not just this position's token.
            for pos in range(row.start, end):
                cell = (row.pages[pos // self.width], pos % self.width)
                self.kv[cell] = context[: pos + 1]
            sample = 1 + sum((i + 1) * t for i, t in enumerate(context[:end])) % 997
            results.append(sample if eos is None else eos)

        events = self.driver.complete(self.flight, results)
        self.log.append(f"complete {results} {events}")
        assert len(events) == len(self.flight)
        for row, result, event in zip(self.flight, results, events):
            req = self.live[row.rid]
            req.ready = row.start + len(row.tokens)
            token, reason = None, ""
            if req.cancelled:
                reason = "cancelled"
            elif req.ready >= len(req.prompt) and eos is not None:
                reason = "stop"
                self.done[row.rid] = req.output
            elif req.ready >= len(req.prompt):
                token = result
                req.output.append(token)
                if len(req.output) == req.limit:
                    reason = "length"
                    self.done[row.rid] = req.output
            actual = (event.rid, event.token, event.finished, event.reason)
            expected = (row.rid, token, bool(reason), reason)
            assert actual == expected, (actual, expected)
            if reason:
                del self.live[row.rid]
        self.flight = []
        for rid, req in self.live.items():
            assert self.rounds < req.deadline, f"request {rid} starved, deadline {req.deadline}"

    def step(self):
        rows = self.plan()
        self.complete()
        return rows

    def drain(self):
        while self.live:
            self.step()
        self.check_pool()


@contextmanager
def trial(binary: str, label: str, pages: int, width: int, batch: int, chunk: int, *,
          backfill=False, work_budget=None):
    driver = Driver(binary, pages, width, batch, chunk, backfill=backfill, work_budget=work_budget)
    history = History(driver, pages, width, batch, chunk, backfill=backfill, work_budget=work_budget)
    try:
        yield history
        history.drain()
    except Exception:
        print(label, (pages, width, batch, chunk), *history.log, sep="\n", file=sys.stderr)
        raise
    finally:
        driver.close()


def chunk_boundaries(binary):
    workload = [([7], 4)]
    for n in (3, 4, 5, 6, 7, 8, 9, 10):
        workload.append((list(range(1, n + 1)), 1 + n % 3))
    workload.append(([1, 2, 3, 4, 5, 6], 1))
    baseline = None
    for batch, chunk in ((1, 16), (3, 4), (3, 1)):
        with trial(binary, "chunk boundaries", 12, 3, batch, chunk) as h:
            for prompt, limit in workload:
                h.submit(prompt, limit)
            if chunk == 1:
                h.step()
                rows = h.step()
                assert {r.rid for r in rows} == {1, 2, 3}, "expected mixed decode and prefill"
            h.drain()
            if baseline is None:
                baseline = h.done
            assert h.done == baseline, "chunk size or batching changed output"


def pressure(binary):
    with trial(binary, "head-of-line pressure", 3, 2, 3, 1) as h:
        h.submit([1, 2, 3, 4, 5, 6, 7])
        h.submit([1, 2], 6)  # One token beyond capacity.
        h.check_pool()
        first = h.submit([10, 11], 3)  # Two pages, including future decode.
        head = h.submit([20, 21, 22], 4)  # Exact pool fit.
        # A one-page arrival would fit beside first, but must not jump head.
        for expected in [first] * 4 + [head] * 6:
            h.submit([100 + h.rounds])
            rows = h.step()
            assert [row.rid for row in rows] == [expected]
        assert head in h.done

    with trial(binary, "single token pool", 1, 1, 1, 1) as h:
        h.submit([11], 2)
        h.submit([11])
        h.submit([11])
        h.submit([12])

    with trial(binary, "request slots under cancellation", 1, 1, 1, 1) as h:
        ids = [h.submit([i]) for i in range(1, 129)]
        h.submit([129])  # Full queue.
        h.plan()
        h.cancel(ids[0])
        h.submit([130])  # The cancelled row still occupies its slot.
        h.cancel(ids[-1])
        h.submit([131])  # The queued row released its slot immediately.
        h.complete()
        h.submit([132])


def cancellation(binary):
    # Three prompt tokens, then two decode inputs. Cancel on both sides of dispatch.
    for before in (True, False):
        for stage in range(5):
            with trial(binary, f"cancel {stage=} {before=}", 3, 2, 2, 1) as h:
                target = h.submit([2, 3, 4], 3)
                queued = h.submit([7, 8, 9, 10, 11, 12])
                for _ in range(stage):
                    h.step()
                if not before:
                    h.plan()
                h.cancel(target)
                h.cancel(queued)
                replacement = h.submit([41, 42, 43, 44, 45, 46])
                if not before:
                    h.complete()
                h.drain()
                assert list(h.done) == [replacement]

    with trial(binary, "duplicate result during cancellation", 2, 2, 1, 2) as h:
        target = h.submit([21, 22, 23])
        old = h.step()
        h.plan()
        h.cancel(target)
        h.submit([31, 32, 33, 34])
        h.replay_stale(old[0])
        h.complete()


def eos_boundary(binary):
    with trial(binary, "EOS on both prefill chunks", 2, 2, 1, 1) as h:
        h.driver.eos = {99}
        rid = h.submit([7, 8], 2)
        h.plan()
        h.complete(eos=99)
        assert rid in h.live and not h.live[rid].output
        h.plan()
        h.complete(eos=99)
        assert not h.live and h.done == {rid: []}


def id_reuse(binary):
    with trial(binary, "previous ticket after ID reuse", 1, 1, 1, 1) as h:
        rid = h.submit([7])
        old = h.step()[0]
        h.submit([8], reuse=rid)
        current = h.plan()[0]
        assert old.ticket != current.ticket
        h.replay_stale(old)
        h.complete()
        assert rid in h.done


def prefix_pressure(binary):
    with trial(binary, "dormant prefix", 3, 2, 2, 2) as h:
        h.submit([11, 12, 13, 14, 15])
        h.drain()
        first = h.submit([21, 22])
        second = h.submit([11, 12, 13, 14, 16])
        # A cache hit still costs capacity if nobody has pinned it.
        assert [row.rid for row in h.step()] == [first]
        assert [(row.rid, row.start) for row in h.step()] == [(second, 4)]

    for cancel in (True, False):
        with trial(binary, f"mid-prefill publication {cancel=}", 3, 2, 2, 2) as h:
            writer = h.submit([11, 12, 13], 2)
            h.plan()
            reader = h.submit([11, 12, 14], 2)
            if cancel:
                h.cancel(writer)
            h.complete()
            starts = {r.rid: r.start for r in h.step()}
            assert starts == ({reader: 0} if cancel else {writer: 2, reader: 2})

    with trial(binary, "shared prefix under pressure", 4, 2, 2, 2) as h:
        prefix = [11, 12, 13, 14]
        h.submit(prefix + [15])
        h.drain()
        h.submit(prefix)
        assert h.step()[0].start == 2, "last prompt token must run"
        h.drain()

        # Each sibling needs three pages. Together they fit only with two shared.
        a = h.submit(prefix + [15], 2)
        b = h.submit(prefix + [16], 2)
        rows = h.plan()
        assert {r.rid: r.start for r in rows} == {a: 4, b: 4}
        assert rows[0].pages[:2] == rows[1].pages[:2]
        h.cancel(a)
        h.complete()
        h.drain()
        assert b in h.done

        # Replacing the entire pool forces eviction of the warm parent and leaf.
        h.submit([21, 22, 13, 14, 25, 26, 27, 28])
        assert h.step()[0].start == 0
        h.drain()
        h.submit(prefix + [15])
        assert h.step()[0].start == 0, "reused an evicted prefix"


def cold_writers(binary):
    for reverse in (False, True):
        with trial(binary, f"private fork reclamation {reverse=}", 4, 2, 2, 2) as h:
            prompts = ([31, 32, 33, 34], [31, 32, 43, 44])
            probes = {h.submit(prompt): prompt + [99] for prompt in prompts}
            h.plan()
            if reverse:
                h.flight.reverse()
            winner, loser = (row.rid for row in h.flight)
            h.complete()
            assert all(h.driver.lookup(probe) == 2 for probe in probes.values())

            # Only the first receipt owns the shared edge. A child of the
            # losing private page would be invisible to lookup but leak a slot.
            tables = {row.rid: row.pages for row in h.step()}
            assert h.driver.lookup(probes[winner]) == 4
            assert h.driver.lookup(probes[loser]) == 2
            stats = h.driver.stats()
            assert (stats["cached"], stats["free"]) == (2, 2), f"private fork leaked pages: {stats}"
            assert stats["pinned"] == stats["committed"] == 0

            h.submit([51, 52, 53, 54])
            h.step()
            replacement, = h.step()
            assert set(replacement.pages) == set(tables[loser]), "wrong fork reclaimed"
            assert h.driver.lookup(probes[winner]) == 4, "evicted the winning fork"

    with trial(binary, "simultaneous cold writers", 6, 2, 2, 2) as h:
        for _ in range(2):
            h.submit([31, 32, 33, 34, 35])
        assert [r.start for r in h.step()] == [0, 0]
        h.drain()
        h.submit([31, 32, 33, 99, 35])
        assert h.step()[0].start == 2, "partial-page divergence"


def fork_matrix(binary):
    """Enumerate a bounded family of three arrivals around a publication."""
    prompts = ([0, 10, 13], [0, 10, 255], [2**32 - 1, 10, 13])
    schedules = product(prompts, prompts, prompts, (3, 4), (True, False),
                        ("keep", "writer", "sibling", "both"))
    count = 0
    for a, b, c, pages, early, abort in schedules:
        label = f"fork {count} {early=} {abort=}"
        with trial(binary, label, pages, 2, 2, 2) as h:
            writer = h.submit(a, 2)
            first, = h.plan()
            if early:
                sibling = h.submit(b, 2)
            if abort in ("writer", "both"):
                h.cancel(writer)
            h.complete()
            if not early:
                sibling = h.submit(b, 2)
            h.plan()
            if abort in ("sibling", "both"):
                h.cancel(sibling)
            last = h.submit(c, 2)
            h.replay_stale(first)
            h.complete()
            h.drain()
            expected = {last}
            if abort in ("keep", "sibling"):
                expected.add(writer)
            if abort in ("keep", "writer"):
                expected.add(sibling)
            assert set(h.done) == expected
        count += 1
    print(f"ok {count} bounded fork histories", flush=True)


def explore(binary: str, seed: int, *, backfill=False, work_budget=None):
    rng = random.Random(seed)
    pages, width = rng.randint(1, 7), rng.randint(1, 4)
    capacity = pages * width
    batch, chunk = rng.randint(1, 4), rng.randint(1, capacity + 1)
    with trial(binary, f"seed {seed} {backfill=} {work_budget=}", pages, width, batch, chunk,
               backfill=backfill, work_budget=work_budget) as h:
        def arrive():
            size = rng.choice([1, capacity, rng.randint(1, capacity)])
            n = rng.randint(1, size)
            prompt = [rng.randint(1, 7) for _ in range(n)]
            if rng.randrange(2):
                prompt[: n - 1] = [1] * (n - 1)
            h.submit(prompt, size - n + 1)

        for _ in range(48):
            for _ in range(rng.randrange(4)):
                if len(h.live) < 10:
                    arrive()
            if h.live and rng.randrange(4) == 0:
                h.cancel(rng.choice(list(h.live)))
            if not h.live:
                arrive()
            rows = h.plan()
            if rng.randrange(3) == 0:
                h.cancel(rng.choice(rows).rid)
            if len(h.live) < 10 and rng.randrange(2):
                arrive()
            h.complete()
    return h.bypasses


def main():
    if not __debug__:
        raise RuntimeError("adversarial checks require Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0, help="first random seed")
    parser.add_argument("--fork-matrix", action="store_true", help="enumerate publication races")
    args = parser.parse_args()
    if args.seeds < 0:
        parser.error("--seeds must be nonnegative")
    cases = (
        chunk_boundaries, pressure, cancellation, eos_boundary, id_reuse,
        prefix_pressure, cold_writers,
    )
    for case in cases:
        case(args.binary)
        print(f"ok {case.__name__}", flush=True)
    if args.fork_matrix:
        fork_matrix(args.binary)
    bypasses = 0
    for seed in range(args.seed, args.seed + args.seeds):
        explore(args.binary, seed)
        bypasses += explore(args.binary, seed, backfill=True)
    print(f"ok {args.seeds} random seeds from {args.seed} under FIFO and backfill ({bypasses} bypasses)")


if __name__ == "__main__":
    main()
