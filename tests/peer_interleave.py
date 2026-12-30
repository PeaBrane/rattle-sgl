"""Check shared-page retirement across ordered pipe receipts and request ID reuse."""

import argparse
from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import product

from tests.fixtures.driver import Driver, Event, PageChecksums, Row


@dataclass
class Work:
    rid: int
    prompt: list[int]
    limit: int
    cursor: int = 0
    output: list[int] = field(default_factory=list)
    row: Row | None = None

    def demand(self, width: int) -> int:
        return (len(self.prompt) + self.limit + width - 2) // width


def issue(driver: Driver, width: int, *expected: Work) -> None:
    rows = driver.plan()
    assert [row.rid for row in rows] == [work.rid for work in expected], rows
    for row, work in zip(rows, expected, strict=True):
        context = work.prompt + work.output
        assert (row.start, row.tokens) == (
            work.cursor, context[work.cursor:work.cursor + width],
        ), (row, work)
        assert row.tokens and row.ticket > 0, row
        assert len(row.pages) == (row.start + len(row.tokens) + width - 1) // width, row
        assert len(set(row.pages)) == len(row.pages), row
        assert all(0 <= page < driver.capacity // width for page in row.pages), row
        if work.row is not None:
            assert row.pages[:len(work.row.pages)] == work.row.pages, (work.row, row)
            assert row.ticket > work.row.ticket, (work.row, row)
        work.row = row
    for row in rows:
        for other in rows:
            if row is not other:
                assert set(row.pages[row.start // width:]).isdisjoint(other.pages), (row, other)


def complete(driver: Driver, worker: PageChecksums, work: Work, *, cancelled: bool = False) -> None:
    row = work.row
    assert row is not None
    end = row.start + len(row.tokens)
    result, = worker.record([row])
    context = work.prompt + work.output
    state = 17
    for token in context[:end]:
        state = (state * 257 + token) % 65521
    assert result == 97 + state % 26, (row, result)
    event = Event(work.rid, None, False, "")
    if cancelled:
        event = Event(work.rid, None, True, "cancelled")
    elif end >= len(work.prompt):
        work.output.append(result)
        final = len(work.output) == work.limit
        event = Event(work.rid, result, final, "length" if final else "")
    assert driver.complete([row], [result]) == [event], (row, event)
    work.cursor = end


def pool(driver: Driver, width: int, waiting: int, hits: int, *owners: Work) -> dict[str, int]:
    # Reconstruct ownership directly from the expected surviving tables. A
    # page with several readers occupies one slot; each row has private debt.
    refs = Counter()
    future = 0
    for work in owners:
        assert work.row is not None
        refs.update(work.row.pages)
        demand = work.demand(width)
        assert len(work.row.pages) <= demand, work
        future += demand - len(work.row.pages)
    stats = driver.stats()
    expected = dict(active=len(owners), waiting=waiting, hits=hits,
                    pinned=len(refs), committed=len(refs) + future)
    assert {key: stats[key] for key in expected} == expected, (stats, expected, owners)
    occupied = driver.capacity // width - stats["free"]
    assert len(refs) <= occupied <= len(refs) + stats["cached"], stats
    assert 0 <= stats["cached"] <= occupied, stats
    return stats


def stale(driver: Driver, *rows: Row) -> None:
    before = driver.stats()
    assert driver.complete(list(rows), [99] * len(rows)) == [
        Event(row.rid, None, False, "stale") for row in rows
    ], rows
    assert driver.stats() == before, rows


def history(binary: str, width: int, depth: int, share_new: bool, order: tuple[str, ...]) -> int:
    prefix = list(range(20, 20 + (depth - 1) * width))
    new_page = list(range(50, 50 + width))
    common = prefix + new_page
    a = Work(2, common + list(range(70, 70 + width)), 3, len(prefix))
    b_prefix = common if share_new else prefix + list(range(80, 80 + width))
    shared = depth if share_new else depth - 1
    b = Work(3, b_prefix + [90], width + 2, shared * width)
    # This waiter fits precisely once A releases its nonshared demand.
    c = Work(4, list(range(110, 110 + (a.demand(width) - shared) * width)), 1)
    replacement = Work(a.rid, [171], 1)
    pages = a.demand(width) + b.demand(width) - shared
    driver = Driver(binary, pages, width, 3, width)
    worker = PageChecksums(pages, width)
    try:
        if prefix:
            seed = Work(1, prefix + [19], 1)
            assert driver.submit(seed.rid, seed.prompt, seed.limit)
            while not seed.output:
                issue(driver, width, seed)
                complete(driver, worker, seed)

        assert driver.submit(a.rid, a.prompt, a.limit)
        issue(driver, width, a)
        earlier = a.row
        assert driver.submit(b.rid, b.prompt, b.limit)
        assert driver.submit(c.rid, c.prompt, c.limit)
        assert driver.lookup(common + [99]) == len(prefix)
        pool(driver, width, 2, len(prefix), a)
        complete(driver, worker, a)
        assert driver.lookup(common + [99]) == len(common)

        issue(driver, width, a, b)
        held = a.row
        sibling_before = b.row
        assert held.pages[:-1] == earlier.pages
        assert held.pages[:shared] == sibling_before.pages[:shared], (held, sibling_before)
        assert set(held.pages[shared:]).isdisjoint(sibling_before.pages[shared:]), (held, sibling_before)
        hits = len(prefix) + shared * width
        assert pool(driver, width, 1, hits, a, b)["committed"] == pages
        candidate = a.prompt + [99]
        assert driver.lookup(candidate) == len(common)

        stopped = a_received = False
        owners = [a, b]
        replayed = 0
        for step in order:
            if step == "stop":
                before = driver.stats()
                assert driver.cancel(a.rid)
                assert not driver.cancel(a.rid)
                stopped = True
                if a_received:
                    owners.remove(a)
                else:
                    assert not driver.submit(replacement.rid, replacement.prompt, replacement.limit)
                    assert driver.stats() == before
                stale(driver, earlier)
                replayed += 1
            elif step == "a":
                stale(driver, replace(held, ticket=b.row.ticket))
                replayed += 1
                complete(driver, worker, a, cancelled=stopped)
                a_received = True
                if stopped:
                    owners.remove(a)
                assert driver.lookup(candidate) == (len(common) if stopped else len(a.prompt))
                stale(driver, held)
                replayed += 1
            else:
                complete(driver, worker, b)
            pool(driver, width, 1, hits, *owners)

        assert len(a.output) == int(order.index("a") < order.index("stop"))
        assert not driver.cancel(a.rid)
        assert driver.submit(replacement.rid, replacement.prompt, replacement.limit)
        pool(driver, width, 2, hits, b)
        stale(driver, earlier, held)
        replayed += 2

        # A's unused reservation and private pin are both needed by C. The
        # replacement stays queued while C spends those slots alongside B.
        for _ in range(c.demand(width)):
            issue(driver, width, b, c)
            assert pool(driver, width, 1, hits, b, c)["committed"] == pages
            complete(driver, worker, c)
            owners = (b,) if c.output else (b, c)
            pool(driver, width, 1, hits, *owners)
            complete(driver, worker, b)
        assert len(c.output) == 1 and len(b.output) < b.limit

        issue(driver, width, b, replacement)
        assert len(b.row.pages) > len(sibling_before.pages)
        assert replacement.row.ticket > held.ticket
        assert replacement.row.pages != held.pages
        pool(driver, width, 0, hits, b, replacement)
        stale(driver, earlier, held, replace(replacement.row, ticket=b.row.ticket))
        replayed += 3
        complete(driver, worker, replacement)
        pool(driver, width, 0, hits, b)
        complete(driver, worker, b)
        while len(b.output) < b.limit:
            issue(driver, width, b)
            pool(driver, width, 0, hits, b)
            complete(driver, worker, b)

        pool(driver, width, 0, hits)
        assert driver.plan() == [] and driver.flush()
        assert driver.stats() == dict(active=0, waiting=0, pinned=0, cached=0,
                                      hits=0, free=pages, committed=0)
        return replayed
    finally:
        driver.close()


def main() -> None:
    if not __debug__:
        raise RuntimeError("peer interleave checks require Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    args = parser.parse_args()
    orders = (("stop", "a", "b"), ("stop", "b", "a"), ("b", "stop", "a"),
              ("a", "stop", "b"), ("b", "a", "stop"))
    histories = replies = 0
    for case in product((2, 3), (1, 2), (False, True), orders):
        try:
            replies += history(args.binary, *case)
        except (AssertionError, RuntimeError) as exc:
            raise AssertionError(f"peer history (width, depth, share_new, order)={case}") from exc
        histories += 1
    print(f"ok {histories} peer histories, {replies} rejected stale or crossed receipts")


if __name__ == "__main__":
    main()
