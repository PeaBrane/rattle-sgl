"""CPU-only private pipe checks. Run this against the newly checked delta executable."""

import sys
from contextlib import closing
from types import SimpleNamespace

from tests.delta_guard import Guard, Refused


def check(binary):
    receipts = []
    with closing(Guard(binary, 2, receipts)) as guard:
        row = SimpleNamespace(ticket=1, pages=[5, 2], start=0)
        first = {i: (object(), object()) for i in (0, 1, 2, 4)}
        second = {i: (object(), object()) for i in first}
        guard.seal(row, [1, 2, 3, 4], first)
        append = SimpleNamespace(ticket=4, pages=[5, 2, 8], start=4)
        if guard.restore(append, [1, 2, 3, 4, 5, 6]) is not first:
            raise AssertionError("wrong continuation")
        guard.seal(append, [1, 2, 3, 4, 5, 6], second)
        resumed = SimpleNamespace(ticket=5, pages=[5, 2, 8, 11], start=6)
        guard.check_stale(resumed, [1, 2, 3, 4, 5, 6, 7])
        if guard.restore(resumed, [1, 2, 3, 4, 5, 6, 7]) is not second:
            raise AssertionError("stale probe damaged later valid restore")
        partial = {**first, 4: (first[4][0], second[4][1])}
        for pages, tokens, offered in [
            ([5, 2], [1, 9, 3, 4, 7], first),
            ([8, 2], [5, 6, 3, 4, 7], first),
            ([5, 2], [1, 2, 3, 4], first),
            ([5, 2], [1, 2, 3, 4, 7], partial),
            ([5, 2], [1, 2, 3, 4, 7], {0: first[0]}),
            ([5, 2], [1, 2, 3, 4, 7], second),
        ]:
            request = SimpleNamespace(ticket=7, pages=pages + [13], start=4)
            try:
                guard.restore(request, tokens, offered=offered)
            except Refused:
                continue
            raise AssertionError("accepted invalid import")
        for token in (7, 8):
            fork = SimpleNamespace(ticket=token, pages=[5, 2, 10 + token], start=4)
            if guard.restore(fork, [1, 2, 3, 4, token]) is not first:
                raise AssertionError("fork lost shared source")
    decisions = [r["accepted"] for r in receipts if r["op"] == "check"]
    if decisions != [1, 0, 4] + [0] * 6 + [1, 1]:
        raise AssertionError(decisions)
    print("joint guard CPU smoke passed", decisions)


if __name__ == "__main__":
    check(sys.argv[1])
