"""Differential and adversarial replay for the checked Linux verifier."""

import itertools
import json
import sys
from collections import Counter

from protocols.spec.adapter import Decision, Verifier

STALE = Decision("stale", 0, 0, ())
INVALID = Decision("invalid", 0, 0, ())
MAX = (1 << 64) - 1


def exhaustive(verifier: Verifier) -> int:
    """Enumerate all pairs over a binary alphabet through five draft positions."""
    ticket = 0
    for n in range(6):
        for draft in itertools.product((0, 1), repeat=n):
            for target in itertools.product((0, 1), repeat=n + 1):
                ticket += 1
                base, pending = ticket % 17, 1 + ticket % 9
                assert verifier.begin(ticket, base, pending, n + 1, draft)
                matched = max(k for k in range(n + 1) if draft[:k] == target[:k])
                expected = Decision(
                    "commit", base + pending + matched, matched,
                    draft[:matched] + (target[matched],),
                )
                assert verifier.done(ticket, target) == expected, (draft, target, expected)
    return ticket


def interleavings(verifier: Verifier, last: int) -> Counter:
    """Permute a cancel, competing replies, a short reply and two foreign events."""
    counts = Counter()
    events = ("cancel", "reply", "retry", "short", "older", "future")
    for ticket, order in enumerate(itertools.permutations(events), start=last + 1):
        assert verifier.begin(ticket, 15, 2, 4, (11, 12, 13))
        # Neither a same-ticket overwrite nor a fresh busy request may rebind this launch.
        assert not verifier.begin(ticket, 100, 1, 1, ())
        assert not verifier.begin(ticket + 1, 200, 2, 2, (99,))
        cancelled = False
        terminal = None
        for op in order:
            if op == "older":
                assert verifier.done(ticket - 1, (1, 2, 3, 4)) == STALE
                continue
            if op == "future":
                assert not verifier.cancel(ticket + 1)
                continue
            if op == "cancel":
                assert verifier.cancel(ticket) == (terminal is None)
                assert not verifier.cancel(ticket)
                cancelled = True
                continue
            target = {
                "reply": (11, 12, 99, 14),
                "retry": (11, 12, 13, 14),
                "short": (11, 12, 13),
            }[op]
            observed = verifier.done(ticket, target)
            if terminal:
                assert observed == STALE, order
                continue
            if cancelled:
                terminal = Decision("cancel", 15, 0, ())
            elif op == "short":
                assert observed == INVALID, order
                continue
            elif op == "reply":
                terminal = Decision("commit", 19, 2, (11, 12, 99))
            else:
                terminal = Decision("commit", 20, 3, (11, 12, 13, 14))
            assert observed == terminal, order
            counts[terminal.status] += 1
        assert terminal is not None
        assert not verifier.begin(ticket, 0, 1, 1, ())
        assert verifier.done(ticket, ()) == STALE
    return counts


def edges(verifier: Verifier) -> None:
    assert verifier.done(0, ()) == STALE
    assert not verifier.begin(0, 0, 1, 1, ())
    assert not verifier.begin(1, 0, 0, 1, ())
    assert not verifier.begin(1, 0, 1, 0, ())
    assert not verifier.begin(1, 0, 1, 2, (7, 8))
    assert not verifier.begin(1, MAX, 1, 1, ())
    assert not verifier.begin(1, MAX - 1, 1, 2, (7,))
    assert not verifier.begin(1, 0, 1, 258, [0] * 257)
    assert verifier.begin(1, MAX - 257, 1, 257, [0] * 256)
    assert verifier.done(1, [1] * 258) == INVALID
    target = (0,) * 256 + ((1 << 32) - 1,)
    assert verifier.done(1, target) == Decision("commit", MAX, 256, target)
    assert verifier.begin(2, 0, MAX, 1, ())
    assert verifier.cancel(2)
    assert not verifier.begin(3, 0, 1, 1, ())
    assert verifier.done(2, ()) == Decision("cancel", 0, 0, ())
    # All three possible extents around a page boundary, same 17-slot issue.
    for accepted in range(3):
        ticket = 3 + accepted
        assert verifier.begin(ticket, 14, 1, 3, (7, 8))
        target = (7, 8)[:accepted] + (99,) * (3 - accepted)
        assert verifier.done(ticket, target) == Decision(
            "commit", 15 + accepted, accepted, target[:accepted + 1],
        )
    assert verifier.begin(MAX, 0, 1, 1, ())
    assert verifier.done(MAX, (0,)) == Decision("commit", 1, 0, (0,))
    assert not verifier.begin(MAX, 0, 1, 1, ())
    assert not verifier.begin(1, 0, 1, 1, ())


def main(binary: str) -> None:
    if not __debug__:
        raise RuntimeError("assertions required")
    with Verifier(binary) as verifier:
        pairs = exhaustive(verifier)
        counts = interleavings(verifier, pairs)
    with Verifier(binary) as verifier:
        edges(verifier)
    print(json.dumps({"pairs": pairs, "event_orders": counts, "edges": "passed"}))


if __name__ == "__main__":
    main(sys.argv[1])
