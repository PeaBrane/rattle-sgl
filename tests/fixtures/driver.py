"""Synchronous, batched control channel to a single-owner Rattle scheduler."""

import subprocess
import sys
from array import array
from dataclasses import dataclass


@dataclass(slots=True)
class Row:
    rid: int
    ticket: int
    start: int
    pages: list[int]
    tokens: list[int]


@dataclass(slots=True)
class Event:
    rid: int
    token: int | None
    finished: bool
    reason: str


class Driver:
    def __init__(
        self, binary: str, num_pages: int, page_size: int, batch_size: int, chunk_size: int,
        *, backfill: bool = False, work_budget: int | None = None,
    ):
        config = (num_pages, page_size, batch_size, chunk_size)
        if not all(type(n) is int and 0 < n <= 2**31 - 1 for n in config):
            raise ValueError("invalid scheduler dimensions")
        self.capacity = page_size * num_pages
        self.eos: set[int] = set()
        command = [binary, "--backfill"] if backfill else [binary]
        if work_budget is not None:
            if backfill or type(work_budget) is not int or not 0 < work_budget < 2**64:
                raise ValueError("invalid backfill budget")
            command = [binary, "--backfill-work", str(work_budget)]
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._write(" ".join(map(str, config)))

    def _write(self, command: str, payload: bytes = b"") -> None:
        self.proc.stdin.write((command + "\n").encode("ascii") + payload)
        self.proc.stdin.flush()

    def _rpc(self, command: str, payload: bytes = b"") -> list[int]:
        self._write(command, payload)
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"scheduler exited during {command[0]} ({self.proc.poll()})")
        return list(map(int, line.split()))

    def submit(self, rid: int, tokens: list[int], limit: int) -> bool:
        if not tokens or not 0 < limit < 2**64:
            return False
        if not 0 < rid < 2**64:
            return False
        try:
            data = self._pack(tokens)
        except (OverflowError, TypeError):
            return False
        return self._rpc(f"B {len(tokens)} {rid} {limit}", data) == [1]

    @staticmethod
    def _pack(tokens: list[int]) -> bytes:
        data = array("I", tokens)
        if data.itemsize != 4:
            raise RuntimeError("requires a 32-bit unsigned int")
        if sys.byteorder != "little":
            data.byteswap()
        return data.tobytes()

    def lookup(self, tokens: list[int]) -> int:
        count, = self._rpc(f"Q {len(tokens)}", self._pack(tokens))
        return count

    def cancel(self, rid: int) -> bool:
        return 0 < rid < 2**64 and self._rpc(f"C {rid}") == [1]

    def plan(self) -> list[Row]:
        parts = self._rpc("P")
        rows = []
        i = 1
        for _ in range(parts[0]):
            rid, ticket, start, pages, tokens = parts[i:i + 5]
            i += 5
            end = i + pages
            rows.append(Row(rid, ticket, start, parts[i:end], parts[end:end + tokens]))
            i = end + tokens
        if i != len(parts):
            raise ValueError("malformed plan")
        return rows

    def complete(self, rows: list[Row], results: list[int]) -> list[Event]:
        if len(rows) != len(results) or any(not 0 <= t < 2**32 for t in results):
            raise ValueError("invalid completion")
        if not rows:
            return []
        codes = self._rpc("D " + " ".join(
            f"{r.rid} {r.ticket} {t} {int(t in self.eos)}" for r, t in zip(rows, results)
        ))
        reasons = ("", "", "length", "cancelled", "stop", "stale")
        return [
            Event(row.rid, token if code in (1, 2) else None, 2 <= code <= 4, reasons[code])
            for row, token, code in zip(rows, results, codes, strict=True)
        ]

    def stats(self) -> dict[str, int]:
        names = ("active", "waiting", "pinned", "cached", "hits", "free", "committed")
        return dict(zip(names, self._rpc("M"), strict=True))

    def flush(self) -> bool:
        return self._rpc("F") == [1]

    def close(self) -> None:
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise
        finally:
            self.proc.stdout.close()
        if self.proc.returncode:
            raise RuntimeError(f"scheduler failed ({self.proc.returncode})")


class PageChecksums:
    """Checksum oracle for forged or withheld receipts in protocol fault tests."""

    def __init__(self, num_pages: int, page_size: int):
        self.kv = [[0] * page_size for _ in range(num_pages)]
        self.width = page_size

    def record(self, rows: list[Row]) -> list[int]:
        result = []
        for row in rows:
            state = 17
            if row.start:
                page, slot = divmod(row.start - 1, self.width)
                state = self.kv[row.pages[page]][slot]
            for pos, token in enumerate(row.tokens, row.start):
                state = (state * 257 + token) % 65521
                page, slot = divmod(pos, self.width)
                self.kv[row.pages[page]][slot] = state
            result.append(97 + state % 26)
        return result
