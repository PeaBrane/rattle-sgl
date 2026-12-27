"""Exercise the checked pipe with an independent handoff and buffer oracle."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from .client import Handoff, Key, Op, Phase, Reply

# A row names the only legal completion or cancellation edges for a fixed key.
EDGES = {
    Phase.IDLE: {},
    Phase.COPYING: {Op.CANCEL: Phase.DRAIN_COPY, Op.COPIED: Phase.READY, Op.FAIL: Phase.RETRYABLE},
    Phase.DRAIN_COPY: {Op.COPIED: Phase.RETIRED, Op.FAIL: Phase.RETIRED},
    Phase.READY: {Op.CANCEL: Phase.RETIRED, Op.FAIL: Phase.RETRYABLE, Op.INSTALL: Phase.DECODING},
    Phase.DECODING: {Op.CANCEL: Phase.DRAIN_DECODE, Op.DONE: Phase.RETIRED},
    Phase.DRAIN_DECODE: {Op.DONE: Phase.RETIRED},
    Phase.RETRYABLE: {Op.CANCEL: Phase.RETIRED},
    Phase.RETIRED: {},
}
SRC = {Phase.COPYING, Phase.DRAIN_COPY, Phase.READY}
DST = SRC | {Phase.DECODING, Phase.DRAIN_DECODE}


class Trace:
    def __init__(self, machine):
        self.machine = machine
        self.phase = Phase.IDLE
        self.key = Key(0, 0, 0)
        self.trace = hashlib.sha256()
        self.events = self.starts = self.grants = self.rejections = 0
        self.released_src = self.released_dst = 0
        self.seen = set()

    def event(self, op, key):
        phase, active = self.phase, self.key
        target, binding = phase, active
        if op == Op.BEGIN and phase not in DST and all(key):
            fresh = key.generation > active.generation and key.attempt == 1
            retry = phase == Phase.RETRYABLE and key == active._replace(attempt=active.attempt + 1)
            if fresh or retry:
                target, binding = Phase.COPYING, key
        elif key == active:
            target = EDGES[phase].get(op, phase)
        expected = Reply(target, binding, target != phase, phase in SRC and target not in SRC,
                         phase in DST and target not in DST, phase == Phase.READY and target == Phase.DECODING)
        got = self.machine.step(op, key)
        if got != expected:
            raise AssertionError((self.events, phase, active, op, key, got, expected))
        self.events += 1
        self.trace.update(f"{int(op)} {key} {got}\n".encode())
        self.phase, self.key = got.phase, got.key
        if not got.changed:
            self.rejections += 1
            return
        for action, applies in (("start", op == Op.BEGIN), ("grant", got.grant),
                                ("source", got.release_src), ("destination", got.release_dst)):
            if not applies:
                continue
            if (action, key) in self.seen:
                raise AssertionError(("double use", key, action))
            self.seen.add((action, key))
        self.starts += op == Op.BEGIN
        self.grants += got.grant
        self.released_src += got.release_src
        self.released_dst += got.release_dst
        if (self.starts - self.released_src, self.starts - self.released_dst) != (target in SRC, target in DST):
            raise AssertionError(("pin leak", self.events, key, got))

    def drain(self):
        for op in (Op.CANCEL, Op.COPIED, Op.DONE):
            self.event(op, self.key)
        if self.phase != Phase.RETIRED:
            raise AssertionError(("stuck", self.key, self.phase))


def exercise(t):
    for op in Op:
        t.event(op, Key(0, 0, 0))
    for invalid in (Key(0, 1, 1), Key(1, 0, 1), Key(1, 1, 0), Key(1, 1, 2)):
        t.event(Op.BEGIN, invalid)

    # Reuse a request ID and a slot across generations. Every ordering of five
    # callbacks includes delayed success, failure and cancellation races.
    generation = 0
    for order in itertools.product(tuple(Op), repeat=5):
        generation += 1
        key = Key(generation, 9, 1)
        t.event(Op.BEGIN, key)
        for op in order:
            t.event(op, key)
        t.drain()

    # Probe each phase against a mismatched generation, request or attempt.
    prefixes = ((), (Op.CANCEL,), (Op.COPIED,), (Op.COPIED, Op.INSTALL),
                (Op.COPIED, Op.INSTALL, Op.CANCEL), (Op.FAIL,), (Op.CANCEL, Op.FAIL))
    for prefix in prefixes:
        generation += 1
        old = Key(generation, 9, 1)
        key = Key(generation, 9, 2)
        t.event(Op.BEGIN, old)
        t.event(Op.FAIL, old)
        t.event(Op.BEGIN, Key(generation, 9, 3))
        t.event(Op.BEGIN, Key(generation, 8, 2))
        t.event(Op.BEGIN, key)
        for op in prefix:
            t.event(op, key)
        for stale in (old, Key(generation - 1, 9, 2), Key(generation, 10, 2), Key(generation, 9, 4)):
            for op in Op:
                t.event(op, stale)
        if t.phase in DST:
            t.event(Op.BEGIN, Key(generation + 1, 9, 1))
        t.drain()

    # The final generation cannot wrap. An earlier attempt's late install
    # while the retried destination is READY must never grant it to decode.
    top = 2**64 - 1
    first = Key(top, top, 1)
    second = Key(top, top, 2)
    t.event(Op.BEGIN, first)
    t.event(Op.FAIL, first)
    t.event(Op.BEGIN, second)
    t.event(Op.COPIED, second)
    t.event(Op.INSTALL, first)
    t.event(Op.INSTALL, second)
    t.event(Op.INSTALL, second)
    t.drain()
    t.event(Op.BEGIN, Key(1, 1, 1))
    t.event(Op.BEGIN, second)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    with Handoff(args.binary) as machine:
        trace = Trace(machine)
        exercise(trace)
    print(json.dumps(dict(events=trace.events, starts=trace.starts, grants=trace.grants,
                          src_releases=trace.released_src, dst_releases=trace.released_dst,
                          ignored=trace.rejections, sha256=trace.trace.hexdigest()), sort_keys=True))


if __name__ == "__main__":
    main()
