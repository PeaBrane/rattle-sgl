"""CPU scheduler and verifier replay. Run python -m tests.spec_batch ./sgl ./spec."""

import itertools
import json
import sys
from contextlib import closing

from protocols.spec.adapter import SpecDriver, Verifier

PROMPT = [10, 11, 12]
WIDTH = 2


def drained(driver):
    stats = driver.stats()
    assert not any(stats[k] for k in ("waiting", "active", "pinned", "committed")), stats
    assert stats["cached"] + stats["free"] == driver.capacity // WIDTH, stats


def check_pairs(driver, verifier):
    pairs = 0
    for n in range(5):
        for proposal in itertools.product((0, 1), repeat=n):
            for target in itertools.product((0, 1), repeat=n + 1):
                accepted = max(i for i in range(n + 1) if proposal[:i] == target[:i])
                expected = proposal[:accepted] + (target[accepted],)
                assert driver.flush() and driver.submit(1, PROMPT, n + 1)
                row = driver.issue(1, list(proposal))
                assert verifier.begin(row.ticket, row.start, len(row.tokens), n + 1, proposal)
                decision = verifier.done(row.ticket, target)
                grant = driver.prepare(row, decision, target)
                assert driver.lookup(PROMPT + list(expected)) == 0
                assert len(grant.destinations) == accepted // WIDTH
                reason, left, tokens = driver.acknowledge(
                    row, grant, cleared=decision.keep, end=len(PROMPT) + n, quiescent=True,
                )
                assert tokens == expected and left == n - accepted
                assert reason == ("length" if not left else "")
                history = PROMPT + list(expected)
                keep = len(history) - 1
                assert driver.lookup(history) == keep // WIDTH * WIDTH
                if left:
                    assert driver.lookup(PROMPT + list(proposal) + [9]) == keep // WIDTH * WIDTH
                    next_row = driver.issue(1, [])
                    assert next_row.start == keep and next_row.tokens == [expected[-1]]
                    assert driver.cancel(1)
                    assert verifier.begin(next_row.ticket, keep, 1, left, [])
                    assert verifier.cancel(next_row.ticket)
                    cancelled = verifier.done(next_row.ticket, ())
                    cleanup = driver.prepare(next_row, cancelled, ())
                    assert driver.acknowledge(
                        next_row, cleanup, cleared=keep, end=keep + 1, quiescent=True,
                    ) == ("cancelled", 0, ())
                drained(driver)
                pairs += 1
    return pairs


def adversarial(driver, verifier):
    assert driver.flush()
    driver.eos = {99}
    assert driver.submit(7, PROMPT, 6)
    assert driver._rpc("SP 7 1 99 99") == [0]
    assert driver._rpc("SP 7 6 1 2 3 4 5 6") == [0]
    proposal = [4, 5, 6, 7, 8]
    target = (4, 5, 6, 7, 99, 20)
    row = driver.issue(7, proposal)
    t = row.ticket
    assert verifier.begin(t, row.start, len(row.tokens), 6, proposal)
    decision = verifier.done(t, target)
    assert driver._rpc(f"SA 7 {t} {t+1} 1 7 8") == [5]
    assert driver._rpc(f"D 7 {t} 123 0") == [5]
    assert driver._rpc("P") == [0]
    before = driver.stats()
    for bad in (
        f"8 {t} 4 7 4 5 6 7 99 20",    # foreign request
        f"7 {t+1} 4 7 4 5 6 7 99 20",  # foreign launch
        f"7 {t} 4 7 4 5 6 7 99",       # missing prediction
        f"7 {t} 5 8 4 5 6 7 99 20",    # commits past mismatch
        f"7 {t} 3 6 4 5 6 7 99 20",    # truncates a valid prefix
        f"7 {t} 4 7 4 5 0 7 99 20",    # hole inside the accepted span
        f"7 {t} 4 8 4 5 6 7 99 20",    # retains rejected slot
    ):
        assert driver._rpc("SG " + bad) == [0], bad
        assert driver.stats() == before
    grant = driver.prepare(row, decision, target)
    g = grant.ticket
    assert len(grant.destinations) == 2 and set(grant.destinations).isdisjoint(row.pages)
    assert driver._rpc(f"SG 7 {t} 4 7 4 5 6 7 99 20") == [0]
    assert driver._rpc(f"D 7 {t} 123 0") == [5]
    held = driver.stats()
    assert held["committed"] == before["committed"] and held["pinned"] == 4
    for bad in (
        f"8 {t} {g} 1 7 8", f"7 {t+1} {g} 1 7 8", f"7 {t} {g+1} 1 7 8",
        f"7 {t} {g} 0 7 8", f"7 {t} {g} 1 6 8", f"7 {t} {g} 1 7 7",
    ):
        assert driver._rpc("SA " + bad) == [5], bad
        assert driver.stats() == held and driver.lookup(PROMPT + proposal) == 0
    assert driver.acknowledge(row, grant, cleared=7, end=8, quiescent=True) == (
        "stop", 0, (4, 5, 6, 7),
    )
    assert driver.lookup(PROMPT + proposal) == 6
    old = f"SA 7 {t} {g} 1 7 8"
    assert driver._rpc(old) == [5]
    drained(driver)

    # Reuse both the request ID and the cached prefix. A stop during
    # promotion requires a *larger* cleanup than the original grant.
    assert driver.submit(7, PROMPT, 6)
    row = driver.issue(7, proposal)
    assert row.start == 2 and row.ticket > g
    assert verifier.begin(row.ticket, row.start, 1, 6, proposal)
    decision = verifier.done(row.ticket, target)
    grant = driver.prepare(row, decision, target)
    held = driver.stats()
    assert driver._rpc(old) == [5] and driver.stats() == held
    assert driver.cancel(7) and not driver.cancel(7)
    current = f"SA 7 {row.ticket} {grant.ticket}"
    assert driver._rpc(current + " 1 7 8") == [5]
    assert driver._rpc(current + " 0 2 8") == [5]
    assert driver.stats() == held
    assert driver._rpc(current + " 1 2 8") == [3, 0]
    assert driver._rpc(current + " 1 2 8") == [5]
    drained(driver)


def orders(driver):
    assert driver.flush()
    driver.eos = set()
    count = 0
    for order in itertools.permutations(("cancel", "ack", "duplicate", "busy", "stale")):
        assert driver.flush() and driver.submit(8, PROMPT, 4)
        row = driver.issue(8, [4, 5, 6])
        t = row.ticket
        g, num, *_ = driver._rpc(f"SG 8 {t} 3 6 4 5 6 7")
        assert num == 1
        cancelled = done = False
        for op in order:
            if op == "cancel":
                assert driver.cancel(8) == (not done)
                cancelled = not done
                continue
            ticket = g - 1 if op == "stale" else g
            quiet = int(op != "busy")
            clear = 0 if cancelled else 6
            reply = driver._rpc(f"SA 8 {t} {ticket} {quiet} {clear} 6")
            if done or not quiet or ticket != g:
                assert reply == [5]
                continue
            assert reply == ([3, 0] if cancelled else [2, 0, 4, 5, 6, 7])
            assert driver.lookup(PROMPT + [4, 5, 6, 7]) == (0 if cancelled else 6)
            done = True
        assert done
        drained(driver)
        count += 1
    return count


def maximum(binary, verifier):
    # Account for every input and reserve no page for the final bonus ID.
    with closing(SpecDriver(binary, 129, WIDTH, 1, 258)) as driver:
        prompt = [1, 2]
        draft = list(range(256))
        target = (*draft, 2**32 - 1)
        assert driver.submit(5, prompt, 257)
        row = driver.issue(5, draft)
        assert verifier.begin(row.ticket, 0, 2, 257, draft)
        decision = verifier.done(row.ticket, target)
        grant = driver.prepare(row, decision, target)
        assert len(set(grant.destinations)) == 128
        assert set(grant.destinations).isdisjoint(row.pages)
        stats = driver.stats()
        assert stats["pinned"] == stats["committed"] == 129 and not stats["cached"]
        assert driver.acknowledge(row, grant, cleared=258, end=258, quiescent=True) == (
            "length", 0, target,
        )
        assert driver.lookup(prompt + list(target)) == 258
        drained(driver)


def main(binary, spec):
    if not __debug__:
        raise RuntimeError("assertions required")
    with closing(SpecDriver(binary, 8, WIDTH, 1, 16)) as driver, Verifier(spec) as verifier:
        pairs = check_pairs(driver, verifier)
        adversarial(driver, verifier)
        events = orders(driver)
    with Verifier(spec) as verifier:
        maximum(binary, verifier)
    print(json.dumps({"pairs": pairs, "event_orders": events, "max_draft": 256, "fences": "passed"}))


if __name__ == "__main__":
    main(*sys.argv[1:])
