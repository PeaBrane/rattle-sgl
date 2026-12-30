"""Blocking private line protocol. Serialize calls to each verifier."""

import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from tests.fixtures.driver import Driver, Row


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


@dataclass(frozen=True)
class Grant:
    ticket: int
    destinations: tuple[int, ...]


class SpecDriver(Driver):
    """One SP, SG and SA exchange per round regardless of acceptance length."""

    def issue(self, rid: int, draft: list[int]) -> Row:
        args = [_uint(t, 32) for t in (*draft, *sorted(self.eos))]
        fields = self._rpc(f"SP {_uint(rid, 64)} {len(draft)} " + " ".join(args))
        if len(fields) < 6 or fields[:2] != [1, rid]:
            raise RuntimeError("speculative launch refused")
        _, _, ticket, start, count, size, *payload = fields
        if ticket <= 0 or count <= 0 or size <= 0 or count + size != len(payload):
            raise RuntimeError("invalid speculative launch")
        return Row(rid, ticket, start, payload[:count], payload[count:])

    def prepare(self, row: Row, decision: Decision, target: tuple[int, ...]) -> Grant:
        if decision.status == "commit":
            if decision.emitted != target[:decision.accepted + 1]:
                raise RuntimeError("verifier output diverged from target")
            payload = " ".join(_uint(t, 32) for t in target)
        elif decision.status == "cancel":
            payload = ""
        else:
            raise RuntimeError(f"invalid speculative decision: {decision.status}")
        fields = self._rpc(
            f"SG {row.rid} {row.ticket} {decision.accepted} {decision.keep} {payload}"
        )
        if len(fields) < 2 or fields[0] <= row.ticket or fields[1] != len(fields) - 2:
            raise RuntimeError("speculative page grant refused")
        return Grant(fields[0], tuple(fields[2:]))

    def acknowledge(
        self, row: Row, grant: Grant, *, cleared: int, end: int, quiescent: bool,
    ) -> tuple[str, int, tuple[int, ...]]:
        fields = self._rpc(
            f"SA {row.rid} {row.ticket} {grant.ticket} {int(quiescent)} {cleared} {end}"
        )
        if len(fields) < 2 or fields[0] not in (1, 2, 3, 4):
            raise RuntimeError("speculative acknowledgement refused")
        code, left, *tokens = fields
        return ("", "", "length", "cancelled", "stop")[code], left, tuple(tokens)
