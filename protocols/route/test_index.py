"""Exercise two live index processes against independently recorded worker histories."""

import argparse
import random
from collections import Counter
from dataclasses import dataclass

from .index import MAX_PAGES, U32, U64, Choice, Index, page_keys


def check_edges(binary):
    abc = page_keys([9, 1, 2, 3, 4, 5, 6], 2)
    assert abc == page_keys([9, 1, 2, 3, 4, 5], 2)
    assert set(abc).isdisjoint(page_keys([8, 1, 2, 3, 4, 5], 2))
    a, b, c = abc
    with Index(binary, 2) as front, Index(binary, 2) as peer:
        assert front.choose(U64, abc).worker == 1
        assert front.choose(U64, abc, exclude=[1]).worker == 0
        assert front.event(0, 3, 7, 1, [a]) == "gap"
        assert front.snapshot(0, 3, 6, 1, [a]) == "ignored"
        assert front.choose(0, abc) == Choice(0, 3, 7, 0, 0, 0, False)
        assert front.snapshot(0, 3, 7, 0, [a], [b, c]) == "applied"
        assert front.choose(1, abc) == Choice(0, 3, 7, 1, 2, 0, True)
        assert peer.choose(1, abc) == Choice(1, 0, 0, 0, 0, 0, False)
        front.snapshot(1, 1, 1, 0, [a, b])
        assert front.choose(1, abc).worker == 1  # Two device hits tie one device + two host.
        assert front.choose(0, abc).worker == 0
        front.event(0, 3, 8, 0, [b, c])
        assert front.choose(1, abc).worker == 0
        front.event(0, 3, 9, 1)
        assert front.choose(0, abc).worker == 1

        # Removing and restoring an intermediate edge cannot revive its old descendants.
        front.event(0, 3, 10, 0, remove=[b])
        assert front.choose(0, abc, [1]).gpu == 1
        assert front.choose(0, abc).worker == 1
        front.event(0, 3, 11, 0, [b])
        assert front.choose(0, abc).gpu == 2
        front.event(0, 3, 12, 0, [c])
        assert front.choose(1, abc).gpu == 3
        front.snapshot(0, 3, 13, 0, [a, c], [b])
        assert front.choose(0, abc, [1]) == Choice(0, 3, 13, 1, 1, 0, True)

        assert front.event(0, 3, 15, 0) == "gap"
        assert front.event(0, 3, 14, 0) == "ignored"
        assert front.event(0, 3, 16, 0) == "gap"
        assert front.snapshot(0, 3, 15, 0, abc) == "ignored"
        assert front.event(0, 4, 0, 0) == "gap"
        assert front.snapshot(0, 3, U64, 0, abc) == "ignored"
        assert front.snapshot(0, 4, 0, 0, [a]) == "applied"
        assert front.event(0, 4, 0, 1, [b]) == "ignored"
        assert front.choose(0, abc, [1]) == Choice(0, 4, 0, 1, 0, 0, True)

        front.snapshot(0, U64, U64 - 1, U32, [U64])
        assert front.event(0, U64, U64, U32, [0]) == "applied"
        assert front.event(0, U64, 0, 0) == "ignored"
        assert front.choose(0, [U64, 0], [1]) == Choice(0, U64, U64, 2, 0, U32, True)
        assert front.choose(0, [U64, 0]).worker == 1

        for reject in (
            lambda: front.event(0, 1, 2, 0, [a], [a]),
            lambda: front.snapshot(0, 2, 1, 0, [U64 + 1]),
            lambda: front.event(1, 2, -1, 0),
            lambda: front.choose(0, abc, [0, 1]),
            lambda: front.choose(0, range(MAX_PAGES + 1)),
            lambda: front.snapshot(2, 1, 0, 0),
            lambda: front.snapshot(True, 1, 0, 0),
        ):
            try:
                reject()
            except ValueError:
                continue
            raise AssertionError("invalid input reached the index")
        full = range(MAX_PAGES)
        assert front.snapshot(1, 2, 1, 0, full) == "applied"
        assert front.choose(1, full).gpu == MAX_PAGES
        assert front.event(1, 2, 2, 0, [U64], remove=[0]) == "applied"
        assert front.event(1, 2, 3, 0, [0]) == "gap"
        assert not front.choose(1, [U64], [0]).ready


@dataclass
class Publication:
    version: tuple[int, int]
    queue: int
    pages: dict[int, tuple[int, int]]
    delta: tuple[list, list, list]


def publish(previous, rng):
    epoch, seq = previous.version
    pages = previous.pages.copy()
    if rng.randrange(17) == 0:
        epoch, seq, pages = epoch + 1, 0, {}
    else:
        seq += 1
    changes = ([], [], [])
    for key in rng.sample(range(8), rng.randrange(5)):
        tier = rng.randrange(3)
        changes[tier].append(key)
        if tier == 2:
            pages.pop(key, None)
        else:
            pages[key] = (seq, tier)
    return Publication((epoch, seq), rng.randrange(5), pages, changes)


def deliver(index, expected, worker, record, snapshot):
    """Use complete publisher histories. The oracle never applies individual page changes."""
    version, anchor = expected[worker]
    epoch, seq = record.version
    if snapshot:
        gpu = [k for k, (_, t) in record.pages.items() if t == 0]
        cpu = set(record.pages) - set(gpu)
        actual = index.snapshot(worker, epoch, seq, record.queue, gpu, cpu)
    else:
        actual = index.event(worker, epoch, seq, record.queue, *record.delta)

    if record.version < version.version or (record.version == version.version and not snapshot):
        result = "ignored"
    elif snapshot:
        expected[worker] = record, seq
        result = "applied"
    elif anchor is not None and (epoch, seq - 1) == version.version:
        expected[worker] = record, anchor
        result = "applied"
    else:
        expected[worker] = record, None
        result = "gap"
    assert actual == result, (worker, expected, record, snapshot, actual, result)
    return result


def oracle(expected, sticky, keys, exclude):
    ranked = []
    for i, (record, anchor) in enumerate(expected):
        if i in exclude:
            continue
        ready = anchor is not None
        gpu = cpu = queue = 0
        if ready:
            queue = record.queue
            # Enumerate all candidate prefix lengths, longest first. Timestamps and tiers
            # must each be nondecreasing. A complete snapshot observes every page at once.
            for size in reversed(range(1, len(keys) + 1)):
                prefix = keys[:size]
                if not set(prefix) <= record.pages.keys():
                    continue
                stamps, tiers = zip(*(record.pages[k] for k in prefix))
                stamps = [max(anchor, s) for s in stamps]
                if stamps == sorted(stamps) and list(tiers) == sorted(tiers):
                    gpu, cpu = tiers.count(0), tiers.count(1)
                    break
        rank = (ready, 2 * gpu + cpu - 4 * queue, -((i - sticky) % len(expected)))
        ranked.append((rank, Choice(i, *record.version, gpu, cpu, queue, ready)))
    return max(ranked)[1]


def replay(binary, seed, steps):
    rng = random.Random(seed)
    initial = Publication((0, 0), 0, {}, ([], [], []))
    history = [[initial] for _ in range(3)]
    counts = Counter()
    with Index(binary, 3) as a, Index(binary, 3) as b:
        replicas = [(a, [(initial, None)] * 3), (b, [(initial, None)] * 3)]
        for step in range(steps):
            worker = rng.randrange(3)
            log = history[worker]
            log.append(publish(log[-1], rng))
            sticky = rng.getrandbits(64)
            keys = rng.sample(range(8), rng.randrange(9))
            exclude = rng.sample(range(3), rng.randrange(3))
            for index, expected in replicas:
                if rng.randrange(4):
                    update = rng.choice(log[1:]) if rng.randrange(5) == 0 else log[-1]
                    snapshot = rng.randrange(4) == 0
                    counts[deliver(index, expected, worker, update, snapshot)] += 1
                else:
                    counts["dropped"] += 1
                choice = index.choose(sticky, keys, exclude)
                answer = oracle(expected, sticky, keys, exclude)
                assert choice == answer, (seed, step, expected, keys, choice, answer)
        # Convergence is conditional on quiescence and a complete refresh for every row.
        for index, expected in replicas:
            for worker, log in enumerate(history):
                assert deliver(index, expected, worker, log[-1], True) == "applied"
        for worker in range(3):
            exclude = set(range(3)) - {worker}
            for key in range(8):
                expected = oracle(replicas[0][1], worker, [key], exclude)
                assert a.choose(worker, [key], exclude) == b.choose(worker, [key], exclude) == expected
    print(f"routing replay seed={seed} choices={2 * steps} deliveries={dict(counts)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run checks without -O")
    check_edges(args.binary)
    replay(args.binary, seed=20261226, steps=1024)
