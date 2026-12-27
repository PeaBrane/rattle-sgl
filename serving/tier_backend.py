"""Serialized HTTP worker for the optional GPU/CPU KV cache."""

from collections.abc import Callable
from threading import Lock
import time
from typing import TYPE_CHECKING

from .driver import Event

if TYPE_CHECKING:
    from .hicache import TieredQwen


class Backend:
    """Run generation and flush on the model thread. Readers only see snapshots."""

    def __init__(self, cache: "TieredQwen"):
        self.cache = cache
        self._slot = Lock()
        self._reset()

    def _reset(self) -> None:
        self._counts = {"spills": 0, "restores": 0, "copy_cancellations": 0, "copy_failures": 0}
        self._refresh()

    def _refresh(self) -> None:
        self._snapshot = {
            **self.cache.driver.stats(),
            **self._counts,
            "cpu_cached": len(self.cache.cpu),
        }

    def stats(self) -> dict[str, int]:
        return self._snapshot.copy()

    def flush(self) -> bool:
        if not self._slot.acquire(blocking=False):
            return False
        try:
            if not self.cache.flush_gpu():
                return False
            for page, image in list(self.cache.cpu.items()):
                if not self.cache.control.evict("cpu", page, image.key):
                    raise RuntimeError("HiCache CPU eviction failed")
                del self.cache.cpu[page]
            self._reset()
            return True
        finally:
            self._slot.release()

    def _poll(self) -> Event | None:
        op, = self.cache.pending.values()
        events = self.cache.poll()
        if not events:
            time.sleep(0)
            return None
        event, = events
        if self.cache.last_error is not None:
            self._counts["copy_failures"] += 1
            self._refresh()
            raise RuntimeError(f"HiCache transfer failed: {self.cache.last_error}")
        if op.cancelled:
            self._counts["copy_cancellations"] += 1
        else:
            self._counts["restores" if op.restore else "spills"] += 1
        return event

    def _retire(self, rid: int) -> Event:
        if not self.cache.pending:
            if not self.cache.cancel(rid):
                raise RuntimeError("HiCache cancellation rejected")
            return Event(rid, None, True, "cancelled")

        op, = self.cache.pending.values()
        if not op.cancelled and not self.cache.cancel_copy(op.ticket):
            raise RuntimeError("HiCache copy cancellation rejected")
        while True:
            event = self._poll()
            if event is not None:
                return event

    def generate(
        self, rid: int, prompt: list[int], limit: int, *,
        emit: Callable[[Event], None], stopped: Callable[[], bool],
    ) -> None:
        if not self._slot.acquire(blocking=False):
            raise RuntimeError("HiCache worker busy")
        try:
            if stopped():
                emit(Event(rid, None, True, "cancelled"))
                return
            self.cache.last_error = None
            if not self.cache.submit(rid, prompt, limit):
                raise ValueError("HiCache request rejected")
            event = None
            while True:
                # Callback failures can be drained safely at these boundaries.
                # Never synthesize an ACK on a model, transport or fence error.
                try:
                    if event is not None and (event.token is not None or event.finished):
                        emit(event)
                        if event.finished:
                            return
                    stop = stopped()
                except BaseException:
                    if rid in self.cache.history:
                        self._retire(rid)
                        self._refresh()
                    raise
                if stop:
                    event = self._retire(rid)
                elif self.cache.pending:
                    event = self._poll()
                    if event is None:
                        continue
                else:
                    events = self.cache.step()
                    if self.cache.pending:
                        event = None
                    else:
                        event, = events
                self._refresh()
        finally:
            self._slot.release()
