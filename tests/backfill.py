"""Run the checked scheduler's ordinary transcript with and without --backfill."""

import argparse
from contextlib import closing
from dataclasses import replace

from tests.fixtures.driver import Driver, Event
from tests.adversarial import explore, trial


CONFIG = (4, 2, 4, 2)  # pages, page width, active limit, chunk
FULL = list(range(20, 28))


def plan(d, ids, committed):
    rows = d.plan()
    assert [r.rid for r in rows] == ids, rows
    stats = d.stats()
    assert stats["active"] == len(ids) and stats["committed"] == committed, stats
    assert stats["pinned"] == len({p for r in rows for p in r.pages}) <= committed, stats
    return rows


def drained(d):
    stats = d.stats()
    assert not any(stats[k] for k in ("waiting", "active", "committed", "pinned")), stats
    assert stats["cached"] + stats["free"] == CONFIG[0], stats
    assert d.flush()


def pressure(d, enabled):
    # One free page beside a three-page incumbent. The second request
    # needs the entire pool. Keep submitting one-page work until it runs.
    assert d.submit(1, [10, 11], 5) and d.submit(2, FULL, 1)
    assert d.submit(3, [30], 2)
    d.eos = {99}
    rows = plan(d, [1, 3] if enabled else [1], 4 if enabled else 3)
    if enabled:
        # Finish the successor before the incumbent's first receipt.
        assert d.complete(rows[1:], [99]) == [Event(3, None, True, "stop")]
        assert d.stats()["committed"] == 3
    assert d.complete(rows[:1], [41]) == [Event(1, 41, False, "")]
    for i in range(4):
        assert d.submit(4 + i, [50 + i], 1)
        row, = plan(d, [1], 3)
        assert row.start == 2 + i and row.tokens == [41 + i]
        assert d.complete([row], [42 + i]) == [Event(1, 42 + i, i == 3, "length" if i == 3 else "")]
    for start in range(0, 8, 2):
        row, = plan(d, [2], 4)
        assert row.start == start and row.tokens == FULL[start:start + 2]
        done = start == 6
        assert d.complete([row], [70]) == [Event(2, 70 if done else None, done, "length" if done else "")]
    if not enabled:
        assert d.cancel(3)
    tail = plan(d, [4, 5, 6, 7], 4)
    assert all(e.reason == "length" for e in d.complete(tail, [80] * 4))
    drained(d)


def shared(d):
    assert d.submit(1, [10, 11], 5) and d.submit(2, FULL, 1)
    assert d.submit(3, [10, 11, 30], 2) and d.submit(4, [40], 1)
    # Neither cold successor page fits in the remaining one. Do not
    # scan past 3, and do not spend the credit on this failed retry.
    a, = plan(d, [1], 3)
    assert d.complete([a], [41]) == [Event(1, 41, False, "")]
    # Five pages of nominal demand fit only by sharing the live first page.
    a, b = plan(d, [1, 3], 4)
    assert a.start == b.start == 2 and a.pages[0] == b.pages[0]
    assert a.pages[1] != b.pages[1] and b.tokens == [30]
    held = d.stats()
    assert held["pinned"] == 3 and held["hits"] == 2
    assert d.cancel(3) and not d.cancel(3)
    assert d.complete([replace(b, ticket=a.ticket)], [71]) == [Event(3, None, False, "stale")]
    assert d.stats() == held
    assert d.complete([b], [71]) == [Event(3, None, True, "cancelled")]
    assert d.stats()["pinned"] == 2 and d.stats()["committed"] == 3
    assert d.complete([a], [42]) == [Event(1, 42, False, "")]
    # A cancelled bypass cannot be replaced. An ID reused for a younger
    # arrival has no bearing on the old head's credit.
    assert d.submit(3, [31], 1)
    a, = plan(d, [1], 3)
    assert a.start == 3 and a.tokens == [42]
    assert d.complete([a], [43]) == [Event(1, 43, False, "")]
    assert d.cancel(4) and d.cancel(3)
    assert d.submit(5, FULL, 1) and d.submit(3, [32], 1)
    assert d.cancel(2)
    # Request 5 now owns the head slot. A stale receipt for ID 3 must
    # leave the replacement ticket and both live reservations untouched.
    a, fresh = plan(d, [1, 3], 4)
    assert fresh.ticket != b.ticket
    held = d.stats()
    assert d.complete([b], [72]) == [Event(3, None, False, "stale")]
    assert d.stats() == held
    assert d.complete([fresh, a], [73, 44]) == [
        Event(3, 73, True, "length"), Event(1, 44, False, ""),
    ]
    assert d.cancel(5) and d.cancel(1)
    drained(d)


def dormant(d):
    assert d.submit(8, [8, 9], 1)
    warm, = plan(d, [8], 1)
    assert d.complete([warm], [88]) == [Event(8, 88, True, "length")]
    assert d.lookup([8, 9, 30]) == 2
    assert d.submit(1, [10, 11], 5) and d.submit(2, FULL, 1)
    assert d.submit(3, [8, 9, 30], 2) and d.submit(4, [40], 1)
    # Cached but unpinned pages still cost capacity. Removing a failed
    # candidate reveals the next one while preserving the unused credit.
    a, = plan(d, [1], 3)
    assert d.stats()["hits"] == 0 and d.cancel(3)
    assert d.complete([a], [41]) == [Event(1, 41, False, "")]
    a, b = plan(d, [1, 4], 4)
    assert d.complete([a, b], [99, 90]) == [
        Event(1, None, True, "stop"), Event(4, 90, True, "length"),
    ]
    assert d.cancel(2)
    drained(d)


def priority(d):
    # The head appears too large until its shared prefix is counted. Both
    # waiters individually fit and only one can win the remaining slot.
    assert d.submit(1, [10, 11], 5)
    a, = plan(d, [1], 3)
    assert d.complete([a], [41]) == [Event(1, 41, False, "")]
    assert d.submit(2, [10, 11, 20], 2) and d.submit(3, [30], 1)
    a, head = plan(d, [1, 2], 4)
    assert head.start == 2 and head.pages[0] == a.pages[0]
    assert d.complete([a, head], [99, 99]) == [
        Event(1, None, True, "stop"), Event(2, None, True, "stop"),
    ]
    last, = plan(d, [3], 1)
    assert d.complete([last], [81]) == [Event(3, 81, True, "length")]
    drained(d)


def tradeoff(binary, incumbent, successor, expected):
    outputs = []
    for enabled, rounds in zip((False, True), expected, strict=True):
        with trial(binary, "full-pool head", 4, 16, 4, 16, backfill=enabled) as h:
            h.submit([100], incumbent)
            h.submit([200] * 64)
            h.submit([300], successor)
            finished = {}
            while h.live:
                for row in h.step():
                    if row.rid in h.done:
                        finished[row.rid] = h.rounds
            assert [finished[rid] for rid in (1, 2, 3)] == rounds, finished
            outputs.append(h.done)
    assert outputs[0] == outputs[1]


def metered(binary):
    # Same batch, multiple grants, then cancellation, reordered/stale receipt,
    # and ID reuse. Neither dismissal nor replay may refresh the waiting head.
    with closing(Driver(binary, *CONFIG, work_budget=3)) as d:
        assert d.submit(1, [10], 4) and d.submit(2, FULL, 1)
        assert d.submit(3, [30], 2) and d.submit(4, [40], 1)
        a, b, c = plan(d, [1, 3, 4], 4)
        assert d.cancel(3)
        assert d.complete([c, b, a], [5, 6, 7]) == [
            Event(4, 5, True, "length"), Event(3, None, True, "cancelled"), Event(1, 7, False, ""),
        ]
        assert d.submit(3, [31], 1)
        a, = plan(d, [1], 2)
        assert d.complete([b], [8]) == [Event(3, None, False, "stale")]
        assert d.complete([a], [8]) == [Event(1, 8, False, "")]
        assert d.cancel(3) and d.cancel(2) and d.cancel(1)
        drained(d)

    for incumbent, limits, expected in (
        (48, [1] * 4, [[48, 52, 53, 53, 53, 53], [48, 52, 1, 53, 53, 53], [48, 52, 1, 2, 3, 4]]),
        (1, [48], [[1, 5, 53], [1, 52, 48], [1, 5, 53]]),
        (1, [4], [[1, 5, 9], [1, 8, 4], [1, 8, 4]]),
    ):
        outputs = []
        for mode, rounds in zip(({}, {"backfill": True}, {"work_budget": 4}), expected, strict=True):
            with trial(binary, "metered", 4, 16, 4, 16, **mode) as h:
                h.submit([100], incumbent)
                h.submit([200] * 64)
                for i, limit in enumerate(limits):
                    h.submit([300 + i], limit)
                finished = {}
                while h.live:
                    for row in h.step():
                        if row.rid in h.done:
                            finished[row.rid] = h.rounds
                assert [finished[i + 1] for i in range(len(rounds))] == rounds, (mode, finished)
                outputs.append(h.done)
        assert outputs[0] == outputs[1] == outputs[2]
    count = sum(explore(binary, seed, work_budget=4) for seed in range(32))
    assert count > 0
    print(f"32 metered histories, {count} bypasses")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("backfill checks require Python assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    args = parser.parse_args()
    metered(args.binary)
    with closing(Driver(args.binary, *CONFIG)) as default:
        pressure(default, False)
    with closing(Driver(args.binary, *CONFIG, backfill=True)) as enabled:
        pressure(enabled, True)
        shared(enabled)
        dormant(enabled)
        priority(enabled)
    tradeoff(args.binary, 48, 1, ([48, 52, 53], [48, 52, 1]))
    tradeoff(args.binary, 1, 48, ([1, 5, 53], [1, 52, 48]))
    print("FIFO and bounded backfill passed with cold, live-shared and dormant prefixes")
