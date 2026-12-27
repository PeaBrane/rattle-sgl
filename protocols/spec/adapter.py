"""Blocking private line protocol. Serialize calls to each verifier."""

import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Decision:
    status: str
    keep: int
    accepted: int
    emitted: tuple[int, ...]


def _uint(value: int, bits: int) -> str:
    if type(value) is not int or not 0 <= value < 1 << bits:
        raise ValueError(f"expected u{bits}")
    return str(value)


class Verifier:
    def __init__(self, binary: str | Path):
        self._child = subprocess.Popen(
            [str(Path(binary).resolve(strict=True))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="ascii",
        )

    def __enter__(self):
        return self

    def __exit__(self, kind, exc, tb):
        self.close()

    def close(self):
        self._child.communicate()
        if self._child.returncode:
            raise subprocess.CalledProcessError(self._child.returncode, self._child.args)

    def _exchange(self, op: str, args: tuple[int, ...], tokens: Iterable[int] = ()) -> list[str]:
        words = [op, *(_uint(arg, 64) for arg in args), *(_uint(t, 32) for t in tokens)]
        self._child.stdin.write(" ".join(words) + "\n")
        self._child.stdin.flush()
        reply = self._child.stdout.readline().split()
        if not reply:
            raise RuntimeError("missing verifier reply")
        return reply

    def _ack(self, op: str, args: tuple[int, ...], tokens: Iterable[int] = ()) -> bool:
        reply = self._exchange(op, args, tokens)
        if reply not in (["0"], ["1"]):
            raise RuntimeError(f"unexpected {op} reply")
        return reply == ["1"]

    def begin(self, ticket: int, base: int, pending: int, remaining: int, draft: Iterable[int]) -> bool:
        return self._ack("B", (ticket, base, pending, remaining), draft)

    def cancel(self, ticket: int) -> bool:
        return self._ack("C", (ticket,))

    def done(self, ticket: int, target: Iterable[int]) -> Decision:
        status, extent, count, *tokens = self._exchange("D", (ticket,), target)
        decision = Decision(status, int(extent), int(count), tuple(map(int, tokens)))
        if status == "commit":
            if not 0 <= decision.accepted <= 256 or len(tokens) != decision.accepted + 1:
                raise RuntimeError("invalid commit length")
        elif status not in ("cancel", "stale", "invalid") or tokens or decision.accepted:
            raise RuntimeError("invalid completion")
        return decision
