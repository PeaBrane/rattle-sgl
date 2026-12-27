"""Explore small plans against an independent set-of-acks oracle on the checked binary."""

from collections import Counter, deque
from dataclasses import dataclass, replace
from itertools import product
import json
import sys

from adapter import Leader, Plan, Snapshot


BOTH = frozenset({0, 1})
OPS = ("ready", "launch", "done", "cancel", "finish", "release")
MAX = 2**64 - 1


@dataclass(frozen=True)
class Model:
    prepared: frozenset[int] = frozenset()
    started: frozenset[int] = frozenset()
    completed: frozenset[int] = frozenset()
    released: frozenset[int] = frozenset()
    index: int = 0
    cancelled: bool = False
    outcome: str | None = None

    def enabled(self, p):
        if self.outcome:
            for rank in BOTH - self.released:
                yield ("release", rank), replace(self, released=self.released | {rank})
            return
        if not self.cancelled:
            yield ("cancel", 0), replace(self, cancelled=True)
            for rank in BOTH - self.prepared:
                yield ("ready", rank), replace(self, prepared=self.prepared | {rank})
        if not self.started and (self.cancelled or self.index == p.count):
            outcome = "abort" if self.cancelled else "commit"
            yield ("finish", 0), replace(self, outcome=outcome)
            return
        if self.prepared != BOTH:
            return
        for rank in BOTH - self.started:
            yield ("launch", rank, self.index), replace(self, started=self.started | {rank})
        if self.started != BOTH:
            return
        for rank in BOTH - self.completed:
            if not self.completed:
                updated = replace(self, completed=frozenset({rank}))
            else:
                updated = Model(prepared=BOTH, index=self.index + 1, cancelled=self.cancelled)
            yield ("done", rank, self.index), updated

    def snapshot(self, p):
        groups = self.prepared, self.started, self.completed, self.released
        phases = tuple(max((i for i, group in enumerate(groups, 1) if r in group), default=0)
                       for r in (0, 1))
        return Snapshot(p, self.index, phases, self.cancelled, self.outcome)


def send(gate, p, action, target=None):
    op, *args = action
    observed = getattr(gate, op)(p, *args)
    if op == "finish":
        expected = target.outcome if target else None
    else:
        expected = target is not None
    assert observed == expected, (p, action, target, expected, observed)


def actions(n):
    for op, rank in product(OPS, (0, 1, 2)):
        if op in ("launch", "done"):
            for index in (*range(n + 1), MAX):
                yield op, rank, index
        else:
            yield op, rank


def explore(binary, n):
    p = Plan(19, 1, 73, n)
    later = replace(p, seq=2)
    counts = Counter()
    # Replay a shortest legal path to every state. Invalid messages must stutter,
    # so the entire rejection matrix can run on a single copy of that state.
    queue = deque([(Model(), ())])
    seen = {Model()}
    while queue:
        state, trace = queue.popleft()
        counts["states"] += 1
        enabled = dict(state.enabled(p))
        assert bool(enabled) == (state.released != BOTH)
        for edge, target in [(None, None), *enabled.items()]:
            with Leader(binary, p.epoch) as gate:
                assert gate.propose(p)
                for prior, reached in trace:
                    send(gate, p, prior, reached)
                assert gate.snapshot() == state.snapshot(p)
                if edge is not None:
                    send(gate, p, edge, target)
                    send(gate, p, edge)  # Lost acknowledgement followed by retry.
                    assert gate.snapshot() == target.snapshot(p), (trace, edge, target)
                    assert gate.decision(p) == target.outcome
                    counts["edges"] += 1
                    if target not in seen:
                        seen.add(target)
                        queue.append((target, (*trace, (edge, target))))
                    continue

                assert not gate.propose(p)
                assert not gate.propose(later, rank=1)
                for action in actions(n):
                    if action not in enabled:
                        send(gate, p, action)
                        counts["rejected"] += 1
                for stale in (replace(p, epoch=18), later, replace(p, tag=74), replace(p, count=n+1)):
                    assert gate.decision(stale) is None
                    for action in enabled:
                        send(gate, stale, action)
                        counts["wrong_identity"] += 1
                assert gate.snapshot() == state.snapshot(p)
                if state.released != BOTH:
                    assert not gate.propose(later)
                    continue

                counts[state.outcome] += 1
                assert gate.propose(later)
                for action in actions(n):
                    send(gate, p, action)
                    counts["stale"] += 1
                assert gate.decision(p) is None
                assert gate.snapshot() == Model().snapshot(later)
    assert counts["abort"] >= n + 1 and counts["commit"] == 1
    return counts


def limits(binary):
    p = Plan(MAX, 1, MAX, MAX)
    with Leader(binary, p.epoch) as gate:
        for bad in (replace(p, seq=MAX), replace(p, seq=0), replace(p, epoch=0),
                    replace(p, tag=0), replace(p, count=0), replace(p, epoch=MAX-1)):
            assert not gate.propose(bad)
        for index in (-1, 2**64, True, "0\n4 0 1 1 1 1 0"):
            try:
                gate.launch(p, 0, index)
            except ValueError:
                continue
            raise AssertionError(index)
        assert gate.propose(p)
        assert gate.ready(p, 1) and gate.ready(p, 0)
        assert not gate.launch(p, 0, MAX-1)
        assert gate.launch(p, 0, 0) and gate.cancel(p)
        assert gate.finish(p) is None
        # A missing peer never grants a timeout-based release.
        for _ in range(32):
            assert not gate.done(p, 0, 0)
            assert not gate.release(p, 1)
            assert not gate.propose(replace(p, seq=2))
        assert gate.launch(p, 1, 0)
        assert gate.done(p, 1, 0) and gate.done(p, 0, 0)
        assert gate.finish(p) == "abort"
        assert gate.release(p, 0) and gate.release(p, 1)
        assert gate.decision(p) == "abort"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("replay requires assertions")
    binary = sys.argv[1]
    limits(binary)
    print(json.dumps({n: explore(binary, n) for n in (1, 2, 3)}, sort_keys=True))
