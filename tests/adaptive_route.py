"""Exercise static and adaptive routing against matched HTTP snapshots."""

import argparse
from contextlib import ExitStack
from typing import NamedTuple

from tests.crtc import CRTC, U64, frame, key, tokens
from tests.local_index import Index
from tests.reactor import listener
from tests.tier_reactor import WIDTH


PATH = (7, 8, 9, 10)
EDGES = tuple((key(PATH[:i]), key(PATH[:i + 1])) for i in range(len(PATH)))
PROMPT = tokens(PATH) + [42]
DOMAIN = 15
COLD = (0, 0, 0, 0, 0)
IDLE = (0, 100, 40, 30, 10)
BUSY = (1_000, 100, 40, 30, 10)
NO_DONOR = (0, 0, 0, 0)


class Adaptive(CRTC):
    def __init__(self, stack, binary, workers):
        self.version = 4
        self.servers = [listener(stack) for _ in range(workers)]
        ports = [server.getsockname()[1] for server in self.servers]
        Index.__init__(self, stack, binary, 48, ports, mode="--adaptive")


class Decision(NamedTuple):
    slot: int
    epoch: int
    seq: int
    gpu: int
    cpu: int
    pressure: int
    donor: int
    donor_epoch: int
    begin: int
    end: int

    def work(self, prompt):
        pulls = self.end - self.begin
        prefill = (len(prompt) - 1) // WIDTH + 1 - self.gpu - self.cpu - pulls
        return prefill, self.cpu + pulls, pulls


def v4(fields, timing):
    return [4, *fields[1:8], *timing, *fields[8:]]


def chosen(index, prompt, expected):
    row = index.read(prompt)
    actual = Decision(*row) if row is not None else None
    assert actual == expected, (index.version, expected, actual)
    return actual


def compare(static, adaptive, frames, timing, *, before, after, prompt=PROMPT):
    static.refresh(*frames)
    adaptive.refresh(*(v4(fields, costs) for fields, costs in zip(frames, timing, strict=True)))
    chosen(static, prompt, before)
    return chosen(adaptive, prompt, after)


def forecast(decision, prompt, timing):
    prefill, restores, pulls = decision.work(prompt)
    queue, page, restore, pull, setup = timing[decision.slot]
    return queue + prefill * page + restores * restore + pulls * pull + (setup if pulls else 0)


def local_costs(binary):
    with ExitStack() as stack:
        static = CRTC(stack, binary, 47, workers=2, version=3)
        adaptive = Adaptive(stack, binary, 2)
        assert adaptive.read(PROMPT) is None
        # Keep the topology fixed while costs cross. The CPU prefix is useful
        # only when its four restores cost less than four pages of prefill.
        fast = (0, 100, 20, 30, 10)
        slow = (0, 100, 180, 30, 10)
        for seq, (timing, slot, work, micros) in enumerate((
            ((fast, IDLE), 0, (1, 4, 0), 180),
            ((slow, IDLE), 1, (5, 0, 0), 500),
            ((fast, IDLE), 0, (1, 4, 0), 180),
            ((slow, COLD), 0, (1, 4, 0), None),
            ((COLD, COLD), 0, (1, 4, 0), None),
        ), 1):
            frames = (frame(seq, cpu=EDGES, domain=0), frame(seq, epoch=9, domain=0))
            host = Decision(0, 8, seq, 0, 4, 0, *NO_DONOR)
            cold = Decision(1, 9, seq, 0, 0, 0, *NO_DONOR)
            result = compare(static, adaptive, frames, timing, before=host, after=(host, cold)[slot])
            assert result.work(PROMPT) == work
            if micros is not None:
                assert forecast(result, PROMPT, timing) == micros

        # Pressure counts never change. The heavier queue can have less work
        # left, and successive snapshots move the winner in either direction.
        for seq, queue in enumerate(((600, 100), (100, 600), (300, 300)), 6):
            frames = (frame(seq, queue=1, domain=0), frame(seq, queue=2, epoch=9, domain=0))
            timing = tuple((wait, *IDLE[1:]) for wait in queue)
            a = Decision(0, 8, seq, 0, 0, 1, *NO_DONOR)
            b = Decision(1, 9, seq, 0, 0, 2, *NO_DONOR)
            # This prompt is sticky to slot 0. It also wins the final local tie.
            assert key(PATH[:1]) % 2 == 0
            result = compare(static, adaptive, frames, timing, before=a, after=b if seq == 6 else a)
            assert forecast(result, PROMPT, timing) == (800 if seq == 8 else 600)

        # Both quotes cross the u32 limit. Wrapping would make slot 0 win.
        frames = (frame(9, queue=1, domain=0), frame(9, queue=2, epoch=9, domain=0))
        timing = tuple((wait, (1 << 32) - 1, *IDLE[2:]) for wait in (6, 4))
        a = Decision(0, 8, 9, 0, 0, 1, *NO_DONOR)
        b = Decision(1, 9, 9, 0, 0, 2, *NO_DONOR)
        result = compare(static, adaptive, frames, timing, before=a, after=b)
        assert forecast(result, PROMPT, timing) == 5 * (1 << 32) - 1


def peer_costs(binary):
    with ExitStack() as stack:
        static = CRTC(stack, binary, 47, workers=3, version=3)
        adaptive = Adaptive(stack, binary, 3)
        assert key(PATH[:1]) % 3 == 0
        for seq, (pull, setup, third, winner, work, micros) in enumerate((
            (30, 10, 59, "peer", (1, 3, 2), 290),
            (90, 10, 80, "destination", (3, 1, 0), 340),
            (30, 60, 80, "destination", (3, 1, 0), 340),
            (30, 10, 58, "local tie", (5, 0, 0), 290),
            (30, 10, 59, "peer", (1, 3, 2), 290),
        ), 1):
            frames = (
                frame(seq, EDGES[:1], EDGES[1:2], domain=DOMAIN),
                frame(seq, cpu=EDGES, queue=2, epoch=9, domain=DOMAIN),
                frame(seq, epoch=10, domain=0),
            )
            timing = ((0, 100, 40, pull, setup), BUSY, (0, third, 40, 30, 10))
            peer = Decision(0, 8, seq, 1, 1, 0, 1, 9, 2, 4)
            destination = Decision(0, 8, seq, 1, 1, 0, *NO_DONOR)
            tied = Decision(2, 10, seq, 0, 0, 0, *NO_DONOR)
            expected = {"peer": peer, "destination": destination, "local tie": tied}[winner]
            result = compare(static, adaptive, frames, timing, before=peer, after=expected)
            assert result.work(PROMPT) == work and forecast(result, PROMPT, timing) == micros

        # A 64-token prompt still needs its last page for logits. The peer
        # range shrinks even though the donor's snapshot has four pages.
        short = PROMPT[:-1]
        clipped = Decision(0, 8, 5, 1, 1, 0, 1, 9, 2, 3)
        chosen(static, short, clipped)
        assert chosen(adaptive, short, clipped).work(short) == (1, 2, 1)

        # A cold third worker turns on fleet-wide static pricing even though
        # it would never win. Losing its snapshot re-enables calibration.
        receiver = frame(6, EDGES[:1], EDGES[1:2], domain=DOMAIN)
        source = frame(6, cpu=EDGES, queue=2, epoch=9, domain=DOMAIN)
        third = frame(6, epoch=10, queue=4, domain=0)
        slow_pull = (0, 100, 40, 90, 10)
        peer = Decision(0, 8, 6, 1, 1, 0, 1, 9, 2, 4)
        compare(static, adaptive, (receiver, source, third), (slow_pull, BUSY, COLD),
                before=peer, after=peer)
        adaptive.refresh(v4(receiver, slow_pull), v4(source, BUSY), b"")
        chosen(adaptive, PROMPT, Decision(0, 8, 6, 1, 1, 0, *NO_DONOR))


def donor_recovery(binary):
    with ExitStack() as stack:
        index = Adaptive(stack, binary, 2)

        def check(seq, donor, expected=NO_DONOR):
            local = v4(frame(seq, EDGES[:1], EDGES[1:2], domain=DOMAIN), IDLE)
            index.refresh(local, donor)
            chosen(index, PROMPT, Decision(0, 8, seq, 1, 1, 0, *expected))

        def snapshot(seq, epoch, *, domain=DOMAIN, timing=BUSY, cpu=EDGES):
            return v4(frame(seq, cpu=cpu, queue=2, epoch=epoch, domain=domain), timing)

        donor = snapshot(1, 9)
        check(1, donor, (1, 9, 2, 4))
        check(2, b"")
        check(3, donor)  # Duplicate cannot renew eligibility after a dropped poll.
        check(4, snapshot(2, 9, domain=DOMAIN + 1))
        check(5, snapshot(3, 9, cpu=EDGES[:2] + EDGES[3:]))
        check(6, snapshot(3, 9))  # Duplicate cannot replace the donor's export gap.
        check(7, snapshot(4, 9), (1, 9, 2, 4))

        # Reject malformed calibrations before updating the incarnation
        # watermark. The valid replacement below has a much smaller epoch.
        for seq, timing in enumerate((
            (1_000, 0, 40, 30, 10),
            (1_000, 100, 40, 30, 1 << 32),
            (0, 100, 40, 30, 10),
        ), 8):
            check(seq, snapshot(seq, U64, timing=timing))
        check(11, snapshot(1, 10), (1, 10, 2, 4))
        check(12, snapshot(5, 9))
        check(13, snapshot(2, 10), (1, 10, 2, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route")
    args = parser.parse_args()
    local_costs(args.route)
    peer_costs(args.route)
    donor_recovery(args.route)
    print("Adaptive routing passed (matched v3/v4 choices, cost reversals, local ties and donor recovery)")
