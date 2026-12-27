"""Differential replay against a logical cache with an independent flight ledger."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random

from .adapter import HiCache, Page


def pressure(cache: HiCache):
    assert cache.seed(0, 19)
    assert cache.seed(1, 23)
    assert cache.pin(0, 19) and cache.pin(0, 19)
    a = cache.offload(0, 1, 19)
    b = cache.offload(1, 0, 23)
    assert b > a > 0
    assert not cache.offload(1, 1, 23)
    assert not cache.restore(1, 2, 19)
    assert not cache.evict("gpu", 1, 23)
    assert cache.complete(b, True)
    assert not cache.complete(b, False)
    assert cache.evict("gpu", 1, 23)
    load = cache.restore(0, 1, 23)
    assert load > b
    assert not cache.pin(1, 23) and not cache.seed(1, 29)
    assert not cache.evict("cpu", 0, 23)
    assert cache.complete(a, False)
    assert cache.state("cpu", 1) == Page(0, 1, 0, 0)
    retry = cache.offload(0, 1, 19)
    assert retry > load
    assert not cache.complete(a, True)
    assert cache.state("cpu", 1) == Page(0, 2, 0, retry)
    assert cache.release(0, 19)
    assert cache.complete(retry, True)
    assert not cache.evict("gpu", 0, 19)
    assert cache.release(0, 19) and not cache.release(0, 19)
    assert cache.evict("gpu", 0, 19)
    assert cache.complete(load, False)
    assert not cache.pin(1, 23)
    assert cache.state("cpu", 0).key == 23
    retry = cache.restore(0, 1, 23)
    assert retry > load and not cache.complete(load, True)
    assert cache.complete(retry, True)
    assert cache.state("gpu", 1) == Page(23, 3, 0, 0)
    assert cache.pin(1, 23) and cache.release(1, 23)


def stress(cache: HiCache, seed: int, steps: int):
    rng = Random(seed)
    slots = [(tier, i) for tier, n in [("gpu", 3), ("cpu", 2)] for i in range(n)]
    visible = {}
    epoch = Counter()
    readers = Counter()
    flights = {}
    serial = 0
    counts = Counter()

    def occupied(p):
        return any(p in pair for pair in flights.values())

    for step in range(steps):
        gpu = ("gpu", rng.randrange(3))
        cpu = ("cpu", rng.randrange(2))
        op = rng.choice(["seed", "offload", "restore", "pin", "release", "evict", "complete"])
        p = cpu if op in ("restore", "evict") else gpu
        if op == "evict" and rng.randrange(2):
            p = gpu
        key = visible.get(p, rng.choice([0, 1, 2, 2**64 - 1]))
        if rng.randrange(6) == 0:
            key = rng.choice([0, 3, 7])
        hit = visible.get(p) == key
        idle = not occupied(p)
        if op == "seed":
            actual = cache.seed(p[1], key)
            expected = bool(key and p not in visible and idle)
            if expected:
                epoch[p] += 1
                visible[p] = key
        elif op == "evict":
            actual = cache.evict(*p, key)
            expected = hit and idle and not readers[p]
            if expected:
                del visible[p]
        elif op in ("pin", "release"):
            actual = getattr(cache, op)(p[1], key)
            expected = hit and (op == "pin" or readers[p] > 0)
            if expected:
                readers[p] += 1 if op == "pin" else -1
        elif op in ("restore", "offload"):
            dst = gpu if op == "restore" else cpu
            actual = getattr(cache, op)(p[1], dst[1], key)
            expected = 0
            if hit and idle and dst not in visible and not occupied(dst):
                serial += 1
                expected = serial
                flights[serial] = (p, dst)
                epoch[dst] += 1
        else:
            ticket = rng.randrange(serial + 2)
            if flights and rng.randrange(3):
                ticket = rng.choice(list(flights))
            ok = bool(rng.randrange(2))
            actual = cache.complete(ticket, ok)
            expected = ticket in flights
            if expected:
                src, dst = flights.pop(ticket)
                if ok:
                    visible[dst] = visible[src]
            op = "success" if ok else "failure"
        assert actual == expected, (seed, step, op, actual, expected)
        counts[op, bool(expected)] += 1
        for slot in slots:
            ticket = next((n for n, pair in flights.items() if slot in pair), 0)
            want = Page(visible.get(slot, 0), epoch[slot], readers[slot], ticket)
            got = cache.state(*slot)
            assert got == want, (seed, step, op, slot, got, want)
    for ticket in flights:
        assert cache.complete(ticket, False)
    for slot, n in readers.items():
        for _ in range(n):
            assert cache.release(slot[1], visible[slot])
    assert all(counts[op, result] for op in ("seed", "evict", "restore", "offload", "pin",
                                             "release", "success", "failure") for result in (True, False))
    print(f"seed={seed} steps={steps} snapshots={steps * len(slots)} counts={dict(counts)}")


def main():
    if not __debug__:
        raise RuntimeError("replay requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    with HiCache(args.binary.resolve(), 3, 2) as cache:
        pressure(cache)
    for seed in (25, 20261226):
        with HiCache(args.binary.resolve(), 3, 2) as cache:
            stress(cache, seed, 12000)


if __name__ == "__main__":
    main()
