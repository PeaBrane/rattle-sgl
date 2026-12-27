"""Rank zero serializes authenticated TP2 messages to one checked gate."""

from dataclasses import dataclass
from pathlib import Path
import subprocess
import threading
from typing import Literal


Decision = Literal["commit", "abort"]
_DECISIONS = (None, "commit", "abort")


@dataclass(frozen=True)
class Plan:
    epoch: int
    seq: int
    tag: int
    count: int


@dataclass(frozen=True)
class Snapshot:
    plan: Plan
    index: int
    phases: tuple[int, int]
    cancelled: bool
    decision: Decision | None


def _word(value: int) -> str:
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError("expected unsigned 64-bit integer")
    return str(value)


class Leader:
    """One volatile controller per TP group. Do not reuse its epoch after failure."""

    def __init__(self, binary: str | Path, epoch: int = 1):
        line = _word(epoch)
        if not epoch:
            raise ValueError("zero epoch")
        self._lock = threading.Lock()
        self._proc = subprocess.Popen(
            [Path(binary).resolve()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="ascii", bufsize=1,
        )
        self._proc.stdin.write(line + "\n")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self) -> None:
        with self._lock:
            with self._proc:
                self._proc.stdin.close()
                if self._proc.wait():
                    raise ChildProcessError(f"rank gate exited {self._proc.returncode}")

    def _request(self, op: int, p: Plan, rank: int, index: int = 0) -> tuple[bool, Snapshot]:
        args = op, rank, p.epoch, p.seq, p.tag, p.count, index
        message = " ".join(map(_word, args)) + "\n"
        with self._lock:
            self._proc.stdin.write(message)
            reply = self._proc.stdout.readline()
        if not reply:
            raise ChildProcessError("rank gate lost")
        changed, epoch, seq, tag, count, pos, a, b, cancelled, decision = map(int, reply.split())
        plan = Plan(epoch, seq, tag, count)
        state = Snapshot(plan, pos, (a, b), bool(cancelled), _DECISIONS[decision] if seq else None)
        return bool(changed), state

    def propose(self, p: Plan, rank: int = 0) -> bool:
        return self._request(0, p, rank)[0]

    def ready(self, p: Plan, rank: int) -> bool:
        return self._request(1, p, rank)[0]

    def launch(self, p: Plan, rank: int, index: int) -> bool:
        return self._request(2, p, rank, index)[0]

    def done(self, p: Plan, rank: int, index: int) -> bool:
        return self._request(3, p, rank, index)[0]

    def cancel(self, p: Plan, rank: int = 0) -> bool:
        return self._request(4, p, rank)[0]

    def finish(self, p: Plan, rank: int = 0) -> Decision | None:
        changed, state = self._request(5, p, rank)
        return state.decision if changed else None

    def release(self, p: Plan, rank: int) -> bool:
        return self._request(6, p, rank)[0]

    def snapshot(self) -> Snapshot:
        return self._request(7, Plan(0, 0, 0, 0), 0)[1]

    def decision(self, p: Plan) -> Decision | None:
        state = self.snapshot()
        return state.decision if state.plan == p else None
