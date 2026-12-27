"""One checked scheduler and handoff slot, two single-GPU Qwen executors."""

from collections.abc import Callable

import torch

from protocols.pd.client import Handoff, Key, Op, Phase
from serving.driver import Driver, Event, Row
from serving.qwen import Qwen

Cancel = Callable[[torch.cuda.Event], bool]


def _planes(worker: Qwen):
    return [plane.flatten(0, 1) for layer in worker.layers for plane in layer.cache]


def _transfer(
    source: Qwen, target: Qwen, pages: list[int], start: int, end: int,
    cancel: Cancel | None = None,
) -> bool:
    """Stage just the initialized interval. Return only after both streams drain."""
    width = source.page_size
    slots = [pages[i // width] * width + i % width for i in range(start, end)]
    src, dst = _planes(source), _planes(target)
    shape = (len(src), len(slots), *src[0].shape[1:])
    host = torch.empty(shape, dtype=src[0].dtype, device="cpu", pin_memory=True)
    with torch.cuda.device(target.stream.device), torch.cuda.stream(target.stream):
        receive = torch.empty_like(host, device=target.stream.device)
        writes = torch.tensor(slots, device=target.stream.device, dtype=torch.long)

    try:
        with torch.cuda.device(source.stream.device), torch.cuda.stream(source.stream):
            reads = torch.tensor(slots, device=source.stream.device, dtype=torch.long)
            packed = torch.empty_like(host, device=source.stream.device)
            for plane, buf in zip(src, packed, strict=True):
                torch.index_select(plane, 0, reads, out=buf)
            host.copy_(packed, non_blocking=True)
            sent = source.stream.record_event()

        with torch.cuda.device(target.stream.device), torch.cuda.stream(target.stream):
            # The host buffer must not be read until the other GPU finishes D2H.
            target.stream.wait_event(sent)
            if cancel is not None:
                before_dma = target.stream.record_event()
            receive.copy_(host, non_blocking=True)
            if cancel is not None:
                after_dma = target.stream.record_event()
                # Exclude time waiting for the gather and D2H from a copy fault.
                before_dma.synchronize()
                if cancel(after_dma):
                    return False
            for plane, buf in zip(dst, receive, strict=True):
                plane.index_copy_(0, writes, buf)
            return True
    finally:
        # Retain staging storage and the scheduler ticket through late cancellation.
        try:
            source.stream.synchronize()
        finally:
            target.stream.synchronize()


class Split:
    """Serial owner of a fresh, batch-one Driver and Handoff. Discard on failure."""

    def __init__(self, scheduler: Driver, protocol: Handoff, prefill: Qwen, decode: Qwen):
        if prefill.stream.device == decode.stream.device:
            raise ValueError("prefill and decode require distinct CUDA devices")
        if (prefill.num_pages, prefill.page_size) != (decode.num_pages, decode.page_size):
            raise ValueError("incompatible page pools")
        if scheduler.capacity != prefill.num_pages * prefill.page_size:
            raise ValueError("incompatible scheduler capacity")
        self.scheduler = scheduler
        self.protocol = protocol
        self.prefill = prefill
        self.decode = decode
        self.busy = False

    def _step(
        self, op: Op, key: Key, phase: Phase, *, src=False, dst=False, grant=False,
    ) -> None:
        reply = self.protocol.step(op, key)
        effects = reply.release_src, reply.release_dst, reply.grant
        if (not reply.changed or reply.key != key or reply.phase != phase
                or effects != (src, dst, grant)):
            raise RuntimeError(f"unexpected handoff reply for {op.name}: {reply}")

    def _cancel(self, rid: int) -> None:
        if not self.scheduler.cancel(rid):
            raise RuntimeError("scheduler rejected in-flight cancellation")

    def _handoff(
        self, row: Row, cancel: Cancel | None, stopped: Callable[[], bool] | None,
    ) -> Key | None:
        key = Key(row.ticket, row.rid, 1)

        def poll(fence: torch.cuda.Event) -> bool:
            requested = cancel is not None and cancel(fence)
            if not requested and (stopped is None or not stopped()):
                return False
            self._step(Op.CANCEL, key, Phase.DRAIN_COPY)
            self._cancel(row.rid)
            return True

        self._step(Op.BEGIN, key, Phase.COPYING)
        end = row.start + len(row.tokens)
        hook = poll if cancel is not None or stopped is not None else None
        installed = _transfer(self.prefill, self.decode, row.pages, 0, end, hook)
        if not installed:
            self._step(Op.COPIED, key, Phase.RETIRED, src=True, dst=True)
            return None
        self._step(Op.COPIED, key, Phase.READY)
        if stopped is not None and stopped():
            self._step(Op.CANCEL, key, Phase.RETIRED, src=True, dst=True)
            self._cancel(row.rid)
            return None
        self._step(Op.INSTALL, key, Phase.DECODING, src=True, grant=True)
        return key

    def _forward(
        self, row: Row, key: Key | None, stopped: Callable[[], bool] | None,
    ) -> int | None:
        if stopped is not None and stopped():
            return None
        worker = self.prefill if key is None else self.decode
        with torch.cuda.device(worker.stream.device):
            token, = worker.forward([row])
        if stopped is not None and stopped():
            return None
        # A later prefill can hit a page completed by the decoder.
        width = worker.page_size
        end = row.start + len(row.tokens)
        if key is not None and end % width == 0:
            _transfer(self.decode, self.prefill, row.pages, end - width, end)
            if stopped is not None and stopped():
                return None
        return token

    @torch.inference_mode()
    def generate(
        self, rid: int, prompt: list[int], limit: int, *, cancel_copy: Cancel | None = None,
        emit: Callable[[Event], None] | None = None, stopped: Callable[[], bool] | None = None,
    ) -> list[int] | None:
        """Stream committed events on the owner thread. Cancellation returns None."""
        if self.busy:
            raise RuntimeError("split slot busy or failed")
        if not self.scheduler.submit(rid, prompt, limit):
            raise ValueError("request rejected")
        self.busy = True
        key = None
        output = []
        while True:
            row, = self.scheduler.plan()
            if row.rid != rid:
                raise RuntimeError("unexpected scheduler request")
            end = row.start + len(row.tokens)
            token = self._forward(row, key, stopped)
            cancelled = token is None
            terminal = token in self.scheduler.eos or len(output) + 1 == limit
            if cancelled:
                self._cancel(rid)
                if key is None:
                    self.prefill.stream.synchronize()
            elif key is None and end == len(prompt) and not terminal:
                key = self._handoff(row, cancel_copy, stopped)
                cancelled = key is None
                if key is not None and stopped is not None and stopped():
                    self._cancel(rid)
                    cancelled = True
            if key is not None and (cancelled or terminal):
                if cancelled:
                    self._step(Op.CANCEL, key, Phase.DRAIN_DECODE)
                self.decode.stream.synchronize()
                self._step(Op.DONE, key, Phase.RETIRED, dst=True)
            # Even an early stop gets a ticket so complete returns the scheduler's
            # own cancellation event. A cancelled ticket ignores its token.
            event, = self.scheduler.complete([row], [0 if token is None else token])
            if event.reason == "stale" or cancelled != (event.reason == "cancelled"):
                raise RuntimeError(f"unexpected scheduler completion: {event}")
            if event.token is not None:
                output.append(event.token)
            if emit is not None and (event.token is not None or event.finished):
                emit(event)
            if event.finished:
                self.busy = False
                return None if cancelled else output
