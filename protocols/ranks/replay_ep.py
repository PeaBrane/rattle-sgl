"""Focused EP2 wire regression. The unchanged ranks replay covers generic ordering."""

import subprocess
import sys
from pathlib import Path

ZERO = (0, 0, 0, 0)
PLAN = (19, 1, 73, 2)
MATRIX = (1, 5, 2, 4)
# Explicit vectors for different cross-traffic in each direction.
DISPATCH = ((1, 5, 1, 2), (2, 4, 5, 4))
COMBINE = ((1, 2, 1, 5), (5, 4, 2, 4))


def check(binary):
    with subprocess.Popen(
        [Path(binary).resolve()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, encoding="ascii", bufsize=1,
    ) as gate:
        gate.stdin.write("ep 19\n")
        state = (19, 0, 0, 0, 0, 4, 4, 0, 2, *ZERO)
        plan = PLAN

        def send(op, rank=0, index=0, wire=ZERO, quiet=0, *, reject=False, identity=None):
            nonlocal state
            msg = (op, rank, *(identity or plan), index, *wire, quiet)
            gate.stdin.write(" ".join(map(str, msg)) + "\n")
            reply = tuple(map(int, gate.stdout.readline().split()))
            if len(reply) != 14 or reply[0] != int(not reject):
                raise AssertionError((msg, reply))
            if reject:
                if reply[1:] != state:
                    raise AssertionError(("rejection mutated state", msg, state, reply))
                return
            prior = state
            state = reply[1:]
            if state == prior or state[:4] != plan or state[9:] != (wire if op == 0 else prior[9:]):
                raise AssertionError(("state or matrix changed incorrectly", msg, prior, state))

        def retire(outcome):
            send(5)
            if state[8] != outcome:
                raise AssertionError(("decision", state))
            send(6)
            send(6, 1)

        send(0, wire=(1 << 30, 0, 0, 0), reject=True)
        send(0, wire=MATRIX, identity=(19, 1, 73, 1), reject=True)
        send(0, wire=MATRIX)
        send(0, wire=ZERO, reject=True)
        send(1, wire=MATRIX)
        send(1, 1, wire=(1, 2, 5, 4), reject=True)
        send(1, 1, wire=MATRIX)
        for i, vectors in enumerate((DISPATCH, COMBINE)):
            wrong = DISPATCH if i else COMBINE
            for r in (0, 1):
                send(2, r, i, wrong[r], reject=True)
                send(2, r, i, vectors[r])
            for r in (1, 0):
                send(3, r, i, vectors[r], reject=True)  # Result ready, still in use.
                send(3, r, i, wrong[r], 1, reject=True)
                send(3, r, i, vectors[r], 1)
            if state[4] != i + 1:
                raise AssertionError(("joint prefix", state))
        retire(1)

        idle = (6, 0, 0, 0)
        for cutoff in (0, 1):
            previous = plan
            plan = (19, plan[1] + 1, 73, 2)
            send(0, wire=idle)
            send(1, wire=idle)
            send(1, 1, wire=idle)
            for i in range(cutoff + 1):
                send(2, 0, i, (6, 0, 6, 0))
                if i == cutoff:
                    send(4)
                    send(5, reject=True)
                send(2, 1, i)
                send(3, 0, i, (6, 0, 6, 0), 1)
                send(3, 1, i, quiet=1, identity=previous, reject=True)
                send(3, 1, i, reject=True)
                send(5, reject=True)
                send(3, 1, i, quiet=1)
            send(2, 1, cutoff + 1, reject=True)
            retire(2)

        plan = (19, plan[1] + 1, 73, 2)
        send(0)
        send(1)
        send(1, 1)
        for i in (0, 1):
            send(2, 1, i)
            send(2, 0, i)
            send(3, 1, i, quiet=1)
            if i:
                send(3, 0, 0, quiet=1, reject=True)
            send(3, 0, i, quiet=1)
        retire(1)
        gate.stdin.close()
        if gate.wait(timeout=5):
            raise ChildProcessError(gate.returncode)


if __name__ == "__main__":
    check(sys.argv[1])
    print("EP2 dispatch, combine, empty peer and cancellation checks passed")
