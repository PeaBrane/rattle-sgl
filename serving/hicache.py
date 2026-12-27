"""Single-owner, page-granular CUDA tiering for the checked scheduler."""

from dataclasses import dataclass, field
from itertools import count

import torch

from protocols.hicache.adapter import HiCache
from serving.driver import Driver, Event, Row
from serving.qwen import Qwen


@dataclass(frozen=True)
class Image:
    key: int
    prefix: tuple[int, ...]


@dataclass
class Transfer:
    row: Row
    image: Image
    cpu: int
    ticket: int
    result: int | None  # Restores have no logits and can only finish intermediate chunks.
    start: torch.cuda.Event = field(default_factory=lambda: torch.cuda.Event(enable_timing=True))
    done: torch.cuda.Event = field(default_factory=lambda: torch.cuda.Event(enable_timing=True))
    cancelled: bool = False
    fenced: bool = False

    @property
    def gpu(self) -> int:
        return self.row.pages[-1]

    @property
    def restore(self) -> bool:
        return self.result is None


def _require(ok: bool, operation: str):
    if not ok:
        raise RuntimeError(f"HiCache rejected {operation}")


class TieredQwen:
    """Own the driver and both tiers exclusively. Set Driver.chunk_size = page_size."""

    def __init__(self, model: Qwen, driver: Driver, control: HiCache, cpu_pages: int):
        self.model = model
        self.driver = driver
        self.control = control
        self.load = torch.cuda.Stream()
        self.spill = torch.cuda.Stream()
        kv = model.layers[0].cache[0]
        self.host = torch.empty(
            (cpu_pages, len(model.layers), 2, *kv.shape[1:]),
            dtype=kv.dtype, device="cpu", pin_memory=True,
        )
        self.gpu: dict[int, Image] = {}
        self.cpu: dict[int, Image] = {}
        self.pending: dict[int, Transfer] = {}
        self.history: dict[int, list[int]] = {}
        self.keys = count(1)
        self.last_error: str | None = None

    def submit(self, rid: int, tokens: list[int], limit: int) -> bool:
        if len(tokens) + limit - 1 > self.model.max_context:
            return False
        if not self.driver.submit(rid, tokens, limit):
            return False
        self.history[rid] = tokens.copy()
        return True

    def cancel(self, rid: int) -> bool:
        if not self.driver.cancel(rid):
            return False
        for op in self.pending.values():
            if op.row.rid == rid:
                op.cancelled = True
                return True
        del self.history[rid]
        return True

    def cancel_copy(self, ticket: int) -> bool:
        op = self.pending.get(ticket)
        return op is not None and self.cancel(op.row.rid)

    def _forget_gpu(self, page: int):
        if page in self.gpu:
            _require(self.control.evict("gpu", page, self.gpu[page].key), "GPU eviction")
            del self.gpu[page]

    def flush_gpu(self) -> bool:
        """Return all scheduler pages to the allocator, retaining the host tier."""
        if self.pending or not self.driver.flush():
            return False
        for page in list(self.gpu):
            self._forget_gpu(page)
        return True

    def _reserve_cpu(self) -> int | None:
        busy = {op.cpu for op in self.pending.values()}
        for page in range(len(self.host)):
            if page not in self.cpu and page not in busy:
                return page
        # FIFO among idle images. A restore still owns its source.
        victim = next((p for p in self.cpu if p not in busy), None)
        if victim is not None:
            _require(self.control.evict("cpu", victim, self.cpu[victim].key), "CPU eviction")
            del self.cpu[victim]
        return victim

    def _forward(self, rows: list[Row]) -> list[int]:
        pins = []
        width = self.model.page_size
        for row in rows:
            for i, page in enumerate(row.pages[:row.start // width], 1):
                image = self.gpu[page]
                if image.prefix != tuple(self.history[row.rid][:i * width]):
                    raise RuntimeError("GPU prefix mismatch")
                _require(self.control.pin(page, image.key), "pin")
                pins.append((page, image.key))
        # forward() materializes greedy IDs on the host. A failed forward poisons
        # the worker, so its read pins and scheduler tickets must stay held.
        results = self.model.forward(rows)
        for page, key in pins:
            _require(self.control.release(page, key), "release")
        return results

    def _copy_page(self, op: Transfer):
        for i, layer in enumerate(self.model.layers):
            for j, tensor in enumerate(layer.cache):
                gpu, cpu = tensor[op.gpu], self.host[op.cpu, i, j]
                target, source = (gpu, cpu) if op.restore else (cpu, gpu)
                target.copy_(source, non_blocking=True)

    def _enqueue(self, op: Transfer):
        _require(op.ticket > 0, "copy reservation")
        self.pending[op.ticket] = op
        stream = self.load if op.restore else self.spill
        stream.wait_stream(self.model.stream)
        with torch.cuda.stream(stream):
            op.start.record()
            try:
                self._copy_page(op)
            except Exception as exc:
                # Submission may already have queued part of this page.
                # Failure to establish quiescence is fatal, never an ACK.
                stream.synchronize()
                self.last_error = str(exc)
                _require(self.cancel_copy(op.ticket), "failed copy cancellation")
            op.done.record()
            op.fenced = True

    def _complete(self, row: Row, result: int) -> Event:
        event, = self.driver.complete([row], [result])
        if event.reason == "stale":
            raise RuntimeError("unexpected stale scheduler completion")
        if event.finished:
            del self.history[row.rid]
        elif event.token is not None:
            self.history[row.rid].append(event.token)
        return event

    def poll(self) -> list[Event]:
        events = []
        for ticket, op in list(self.pending.items()):
            # CUDA treats an unrecorded event as complete. Never consume it.
            if not op.fenced:
                raise RuntimeError("missing HiCache completion fence")
            if not op.done.query():
                continue
            _require(self.control.complete(ticket, not op.cancelled), "copy completion")
            if op.cancelled:
                if not op.restore:
                    self._forget_gpu(op.gpu)
            elif op.restore:
                self.gpu[op.gpu] = op.image
            else:
                self.cpu[op.cpu] = op.image
            # The scheduler ignores the token on intermediate chunks and cancellation.
            events.append(self._complete(op.row, 0 if op.restore else op.result))
            del self.pending[ticket]
        return events

    def _restore(self, row: Row, prefix: tuple[int, ...]) -> bool:
        for cpu, image in self.cpu.items():
            if image.prefix != prefix:
                continue
            ticket = self.control.restore(cpu, row.pages[-1], image.key)
            if ticket:
                self._enqueue(Transfer(row, image, cpu, ticket, None))
                return True
        return False

    def _publish(self, row: Row, result: int, end: int) -> bool:
        page = row.pages[-1]
        image = Image(next(self.keys), tuple(self.history[row.rid][:end]))
        _require(self.control.seed(page, image.key), "seed")
        self.gpu[page] = image
        if any(other.prefix == image.prefix for other in self.cpu.values()):
            return False
        cpu = self._reserve_cpu()
        if cpu is None:
            return False
        ticket = self.control.offload(page, cpu, image.key)
        self._enqueue(Transfer(row, image, cpu, ticket, result))
        return True

    @torch.inference_mode()
    def step(self) -> list[Event]:
        """Issue one batch. Drain pending copies with poll() before planning again."""
        if self.pending:
            raise RuntimeError("outstanding HiCache transfers")
        width = self.model.page_size
        compute = []
        for row in self.driver.plan():
            tokens = self.history[row.rid]
            end = row.start + len(row.tokens)
            if row.start // width != (end - 1) // width or tokens[row.start:end] != row.tokens:
                raise RuntimeError("invalid HiCache plan")
            if row.start % width == 0:
                self._forget_gpu(row.pages[-1])
            if len(row.tokens) == width and end < len(tokens):
                if self._restore(row, tuple(tokens[:end])):
                    continue
            compute.append(row)

        events = []
        for row, result in zip(compute, self._forward(compute), strict=True):
            end = row.start + len(row.tokens)
            if end % width == 0 and self._publish(row, result, end):
                continue
            events.append(self._complete(row, result))
        return events
