"""Blocking single-owner adapter from greedy verification to HTTP token events."""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock
from typing import TYPE_CHECKING

from serving.driver import Event

if TYPE_CHECKING:
    from serving.speculative import Decoder, Result


class Backend:
    """Run generation and flush on the model thread. Readers see snapshots."""

    def __init__(self, decoder: Decoder):
        self.decoder = decoder
        self._eos = tuple(decoder.driver.eos)
        self._slot = Lock()
        self._failed = False
        self._counts = dict(rounds=0, proposed=0, accepted=0, cancelled_rounds=0, generated_tokens=0)
        self._refresh()

    def _check(self) -> None:
        if self._failed:
            raise RuntimeError("speculative worker failed")

    def _refresh(self) -> None:
        self._snapshot = {**self.decoder.driver.stats(), **self._counts}

    def stats(self) -> dict[str, int]:
        self._check()
        return self._snapshot.copy()

    def flush(self) -> bool:
        self._check()
        if not self._slot.acquire(blocking=False):
            return False
        try:
            if not self.decoder.driver.flush():
                return False
            self._refresh()
            return True
        finally:
            self._slot.release()

    def _cancel(self) -> None:
        decoder = self.decoder
        trial = decoder.current
        if trial is not None:
            if not decoder.cancel(trial.ticket):
                raise RuntimeError("live speculative cancellation rejected")
            result = decoder.finish(trial)
            if result is None or result.reason != "cancelled" or result.tokens:
                raise RuntimeError("speculative cancellation did not retire")
            self._counts["cancelled_rounds"] += 1
        elif decoder.remaining:
            # No ticket is outstanding between rounds. The scheduler releases
            # this request immediately without another GPU launch.
            if not decoder.driver.cancel(decoder.rid):
                raise RuntimeError("idle speculative cancellation rejected")
            decoder.remaining = 0
        self._refresh()
        if any(self._snapshot[key] for key in ("waiting", "active", "pinned", "committed")):
            raise RuntimeError("speculative cancellation left a live request")

    def _publish(
        self, rid: int, result: Result,
        emit: Callable[[Event], None], stopped: Callable[[], bool],
    ) -> bool:
        self._counts["accepted"] += result.accepted
        self._counts["generated_tokens"] += len(result.tokens)
        self._refresh()
        for i, token in enumerate(result.tokens, 1):
            if stopped():
                return False
            final = result.reason == "length" and i == len(result.tokens)
            emit(Event(rid, token, final, "length" if final else ""))
        if result.reason == "stop":
            if stopped():
                return False
            emit(Event(rid, None, True, "stop"))
        return True

    def generate(
        self, rid: int, prompt: list[int], limit: int, *,
        emit: Callable[[Event], None], stopped: Callable[[], bool],
    ) -> None:
        """Emit only committed IDs, followed by exactly one terminal outcome."""
        self._check()
        if not self._slot.acquire(blocking=False):
            raise RuntimeError("speculative worker already occupied")
        decoder = self.decoder
        try:
            if stopped():
                emit(Event(rid, None, True, "cancelled"))
                return
            decoder.start(prompt, limit, eos=self._eos)
            while not stopped():
                trial = decoder.stage()
                self._counts["rounds"] += 1
                self._counts["proposed"] += len(trial.draft)
                if stopped():
                    break
                result = decoder.finish(trial, stopped=stopped)
                if result is not None and result.reason == "cancelled":
                    if result.tokens or decoder.remaining or not stopped():
                        raise RuntimeError("invalid late cancellation")
                    self._counts["cancelled_rounds"] += 1
                    break
                if (
                    result is None or result.reason not in ("", "length", "stop")
                    or bool(result.reason) != (decoder.remaining == 0)
                    or (not result.tokens and result.reason != "stop")
                ):
                    raise RuntimeError("unexpected speculative completion")
                if not self._publish(rid, result, emit, stopped):
                    break
                if result.reason:
                    return
            self._cancel()
            emit(Event(rid, None, True, "cancelled"))
        except BaseException:
            # An interrupted device write or pipe exchange has unknown state.
            # The owner must close both children and discard the executor.
            self._failed = True
            raise
        finally:
            self._slot.release()
