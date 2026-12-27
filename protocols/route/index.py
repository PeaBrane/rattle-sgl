"""Private, synchronous transport for one frontend's advisory router process."""

import hashlib
import struct
import subprocess
from dataclasses import dataclass
from itertools import islice

MAX_WORKERS = 256
MAX_PAGES = 65536
U32 = (1 << 32) - 1
U64 = (1 << 64) - 1


def _number(value, limit=U64):
    if type(value) is not int or not 0 <= value <= limit:
        raise ValueError(f"expected an integer in [0, {limit}]")
    return value


def _bounded(values, count, limit=U64):
    result = [_number(value, limit) for value in islice(values, count + 1)]
    if len(result) > count:
        raise ValueError(f"expected at most {count} entries")
    return result


def page_keys(tokens, page_size):
    """Fingerprint every full, rooted page. Use tokens[:-1] for a logits query."""
    if not _number(page_size, U32):
        raise ValueError("page size must be positive")
    prefix = hashlib.blake2b(struct.pack("<I", page_size), digest_size=8, person=b"sgl-route-v1")
    keys = []
    for i, token in enumerate(tokens, 1):
        prefix.update(struct.pack("<I", _number(token, U32)))
        if i % page_size == 0:
            keys.append(int.from_bytes(prefix.digest(), "little"))
    return keys


@dataclass(frozen=True)
class Choice:
    worker: int
    epoch: int
    seq: int
    gpu: int
    cpu: int
    queue: int
    ready: bool


class Index:
    """One serial owner. Hints can choose a destination, never a cache offset."""

    def __init__(self, binary, workers):
        if not _number(workers, MAX_WORKERS):
            raise ValueError("no workers")
        self.workers = workers
        self._proc = subprocess.Popen(
            [binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="ascii",
        )
        self._proc.stdin.write(f"{workers}\n")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            self._proc.stdin.close()
        finally:
            self._proc.stdout.close()
            self._proc.wait()

    def _send(self, *words):
        self._proc.stdin.write(" ".join(map(str, words)) + "\n")
        self._proc.stdin.flush()
        response = self._proc.stdout.readline()
        if not response:
            raise RuntimeError("routing index closed the pipe")
        return response.strip()

    def _update(self, op, worker, epoch, seq, queue, gpu, cpu, remove):
        device = _bounded(gpu, MAX_PAGES)
        host = _bounded(cpu, MAX_PAGES - len(device))
        removed = _bounded(remove, MAX_PAGES)
        keys = device + host + removed
        if len(set(keys)) != len(keys):
            raise ValueError("each page must have exactly one disposition")
        response = self._send(
            op, _number(worker, self.workers - 1), _number(epoch), _number(seq),
            _number(queue, U32), len(device), len(host), *keys,
        )
        if response not in {"ignored", "applied", "gap"}:
            raise RuntimeError("invalid routing update reply")
        return response

    def snapshot(self, worker, epoch, seq, queue, gpu=(), cpu=()):
        return self._update("S", worker, epoch, seq, queue, gpu, cpu, ())

    def event(self, worker, epoch, seq, queue, put_gpu=(), put_cpu=(), remove=()):
        return self._update("E", worker, epoch, seq, queue, put_gpu, put_cpu, remove)

    def choose(self, sticky, keys, exclude=()):
        excluded = set(_bounded(exclude, self.workers, self.workers - 1))
        if len(excluded) == self.workers:
            raise ValueError("no reachable worker")
        reply = self._send(
            "Q", _number(sticky) % self.workers, len(excluded), *excluded,
            *_bounded(keys, MAX_PAGES),
        )
        worker, epoch, seq, gpu, cpu, queue, ready = map(int, reply.split())
        if worker in excluded or not 0 <= worker < self.workers or ready not in (0, 1):
            raise RuntimeError("invalid routing choice")
        return Choice(worker, epoch, seq, gpu, cpu, queue, bool(ready))
