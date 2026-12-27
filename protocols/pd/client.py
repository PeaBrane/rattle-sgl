"""Private, synchronous pipe to one prefill/decode handoff slot."""

import subprocess
from enum import IntEnum
from pathlib import Path
from threading import Lock
from typing import NamedTuple


class Op(IntEnum):
    BEGIN = 1
    COPIED = 2
    INSTALL = 3
    DONE = 4
    CANCEL = 5
    FAIL = 6


class Phase(IntEnum):
    IDLE = 0
    COPYING = 1
    DRAIN_COPY = 2
    READY = 3
    DECODING = 4
    DRAIN_DECODE = 5
    RETRYABLE = 6
    RETIRED = 7


class Key(NamedTuple):
    generation: int
    request: int
    attempt: int


class Reply(NamedTuple):
    phase: Phase
    key: Key
    changed: bool
    release_src: bool
    release_dst: bool
    grant: bool


class Handoff:
    """A lost reply is ambiguous. Quarantine both buffers on any pipe failure."""

    def __init__(self, binary: str | Path):
        self._lock = Lock()
        self._failed = False
        self._proc = subprocess.Popen(
            [str(Path(binary).resolve())], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, encoding="ascii",
        )

    def __enter__(self):
        return self

    def step(self, op: Op, key: Key) -> Reply:
        if not isinstance(op, Op) or not isinstance(key, Key):
            raise TypeError("expected Op and Key")
        if any(type(n) is not int or not 0 <= n < 2**64 for n in key):
            raise ValueError("expected unsigned 64-bit key fields")
        with self._lock:
            if self._failed:
                raise RuntimeError("handoff unavailable")
            self._failed = True
            self._proc.stdin.write(f"{int(op)} {key.generation} {key.request} {key.attempt}\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            if not line.endswith("\n"):
                raise RuntimeError("handoff closed before acknowledgment")
            p, g, r, a, *flags = map(int, line.split())
            if len(flags) != 4 or any(n not in (0, 1) for n in flags):
                raise RuntimeError("invalid acknowledgment flags")
            reply = Reply(Phase(p), Key(g, r, a), *map(bool, flags))
            self._failed = False
            return reply

    def close(self):
        with self._lock:
            self._failed = True
            try:
                self._proc.stdin.close()
            finally:
                self._proc.stdout.close()
                self._proc.wait()

    def __exit__(self, exc_type, exc, tb):
        self.close()
        if exc_type is None and self._proc.returncode:
            raise subprocess.CalledProcessError(self._proc.returncode, self._proc.args)
