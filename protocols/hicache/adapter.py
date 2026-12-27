"""Single-owner client for the checked page protocol. Only complete quiescent DMA."""

from dataclasses import dataclass
from pathlib import Path
from subprocess import PIPE, Popen


@dataclass(frozen=True)
class Page:
    key: int
    generation: int
    readers: int
    ticket: int

    @property
    def mode(self) -> str:
        if self.ticket:
            return "outgoing" if self.key else "incoming"
        return "ready" if self.key else "free"


class HiCache:
    def __init__(self, binary: str | Path, gpu_pages: int, cpu_pages: int):
        self._capacity = {"gpu": gpu_pages, "cpu": cpu_pages}
        if any(type(n) is not int or not 1 <= n <= 2**24 for n in self._capacity.values()):
            raise ValueError("invalid cache capacity")
        self._proc = Popen([str(binary)], stdin=PIPE, stdout=PIPE, text=True, bufsize=1)
        try:
            if self._call("init", gpu_pages, cpu_pages) != 1:
                raise RuntimeError("HiCache initialization refused")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self._proc.stdin.closed:
            return
        self._proc.stdin.close()
        self._proc.stdout.close()
        code = self._proc.wait()
        if code:
            raise RuntimeError(f"HiCache controller exited with status {code}")

    def _request(self, op: str, *args: int) -> list[int]:
        if any(type(a) is not int or not 0 <= a < 2**64 for a in args):
            raise ValueError("expected unsigned 64-bit argument")
        line = " ".join(map(str, (op, *args)))
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        reply = self._proc.stdout.readline()
        if not reply:
            raise RuntimeError("HiCache controller disconnected")
        return [int(s) for s in reply.split()]

    def _call(self, op: str, *args: int) -> int:
        result, = self._request(op, *args)
        return result

    def _slot(self, tier: str, page: int) -> int:
        if tier not in self._capacity:
            raise ValueError("unknown cache tier")
        if type(page) is not int or not 0 <= page < self._capacity[tier]:
            raise IndexError("cache page out of range")
        return page

    def seed(self, gpu: int, key: int) -> bool:
        return self._call("seed", self._slot("gpu", gpu), key) == 1

    def offload(self, gpu: int, cpu: int, key: int) -> int:
        return self._call("offload", self._slot("gpu", gpu), self._slot("cpu", cpu), key)

    def restore(self, cpu: int, gpu: int, key: int) -> int:
        return self._call("restore", self._slot("cpu", cpu), self._slot("gpu", gpu), key)

    def complete(self, ticket: int, ok: bool) -> bool:
        if type(ok) is not bool:
            raise ValueError("copy status must be boolean")
        return self._call("complete", ticket, int(ok)) == 1

    def pin(self, gpu: int, key: int) -> bool:
        return self._call("pin", self._slot("gpu", gpu), key) == 1

    def release(self, gpu: int, key: int) -> bool:
        return self._call("release", self._slot("gpu", gpu), key) == 1

    def evict(self, tier: str, page: int, key: int) -> bool:
        return self._call("evict", int(tier == "cpu"), self._slot(tier, page), key) == 1

    def state(self, tier: str, page: int) -> Page:
        return Page(*self._request("state", int(tier == "cpu"), self._slot(tier, page)))
