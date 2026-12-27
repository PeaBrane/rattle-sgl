"""Serial greedy Qwen verification with a private speculative KV window."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace

import torch

from protocols.spec.adapter import Grant, SpecDriver, Verifier
from serving.driver import Row
from serving.qwen import Qwen


def ngram(history: list[int], width: int) -> list[int]:
    """Continue the longest recent suffix, breaking ties by recency."""
    for size in range(min(8, len(history) - 1), 0, -1):
        suffix = history[-size:]
        for end in range(len(history) - 1, max(size - 1, len(history) - 513), -1):
            if history[end - size:end] == suffix:
                return history[end:end + width]
    return []


@dataclass(frozen=True)
class Trial:
    ticket: int
    base: int
    pages: tuple[int, ...]
    draft: tuple[int, ...]
    target: tuple[int, ...]


@dataclass(frozen=True)
class Result:
    tokens: tuple[int, ...]
    accepted: int
    keep: int
    reason: str


@torch.inference_mode()
def _verify(model: Qwen, row: Row, draft: list[int]) -> tuple[int, ...]:
    if not draft:
        return tuple(model.forward([row]))

    # Qwen.forward projects only the last position per row. Project the
    # pending tail and every draft position in one causal attention pass.
    inputs, plan = model._pack([replace(row, tokens=row.tokens + draft)])
    with torch.cuda.stream(model.stream):
        model.prefill.plan(
            *plan, 16, 8, 128, model.page_size,
            causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
        )
        tails = torch.arange(len(row.tokens) - 1, inputs.shape[1], device="cuda")
        logits = model._run(model.prefill, inputs.cuda(non_blocking=True), tails)
        return tuple(logits.argmax(-1).tolist())


class Decoder:
    """One owner, one request at a time. Use open_decoder to reserve scratch pages."""

    def __init__(self, model: Qwen, driver: SpecDriver, verifier: Verifier, width: int):
        self.model = model
        self.driver = driver
        self.verifier = verifier
        self.width = width
        self.pool = driver.capacity // model.page_size
        self.rid = 0
        self.remaining = 0
        self.current: Trial | None = None

    def start(self, prompt: list[int], limit: int, eos: Sequence[int] = ()) -> None:
        if self.remaining:
            raise RuntimeError("request already active")
        if not prompt or limit < 1 or len(prompt) + limit - 1 > self.model.max_context:
            raise ValueError("invalid generation length")
        self.rid += 1
        if not self.driver.submit(self.rid, prompt, limit):
            raise ValueError("scheduler rejected request")
        self.driver.eos = set(eos)
        self.history = prompt.copy()
        self.remaining = limit

    def stage(self, proposal: Sequence[int] | None = None) -> Trial:
        if not self.remaining or self.current is not None:
            raise RuntimeError("no request ready for verification")
        budget = min(self.width, self.remaining - 1)
        if proposal is None:
            proposal = ngram(self.history, budget) if budget else []
        draft = []
        for token in proposal[:budget]:
            if token in self.driver.eos:
                break
            draft.append(token)

        row = self.driver.issue(self.rid, draft)
        if row.rid != self.rid or self.history[row.start:] != row.tokens:
            raise RuntimeError("expected the entire pending suffix")
        if not self.verifier.begin(row.ticket, row.start, len(row.tokens), self.remaining, draft):
            raise RuntimeError("speculative transaction refused")

        # Extra pages must not alias even a dormant scheduler cache edge.
        count = (len(self.history) + len(draft) - 1) // self.model.page_size + 1
        pages = row.pages + list(range(self.pool, self.pool + count - len(row.pages)))
        target = _verify(self.model, replace(row, pages=pages), draft)
        self.model.stream.synchronize()
        self.row = row
        self.current = Trial(row.ticket, row.start, tuple(pages), tuple(draft), target)
        return self.current

    def cancel(self, ticket: int) -> bool:
        """Cancel a staged write. Its pages remain pinned until finish."""
        if not self.verifier.cancel(ticket):
            return False
        if not self.driver.cancel(self.rid):
            raise RuntimeError("scheduler rejected live cancellation")
        return True

    def _clear(self, pages: tuple[int, ...], start: int, end: int) -> None:
        width = self.model.page_size
        while start < end:
            index, offset = divmod(start, width)
            count = min(end - start, width - offset)
            for layer in self.model.layers:
                for cache in layer.cache:
                    cache[pages[index], offset:offset + count].zero_()
            start += count

    def _promote(self, trial: Trial, grant: Grant, keep: int) -> None:
        width = self.model.page_size
        first = len(self.row.pages)
        needed = max(0, (keep + width - 1) // width - first)
        pages = grant.destinations
        if (
            len(pages) != needed or len(set(pages)) != needed
            or not set(pages).isdisjoint(self.row.pages)
            or any(not 0 <= page < self.pool for page in pages)
        ):
            raise RuntimeError("invalid speculative destination pages")
        for index, dst in enumerate(pages, first):
            src = trial.pages[index]
            if src < self.pool:
                raise RuntimeError("invalid speculative scratch source")
            count = min(width, keep - index * width)
            for layer in self.model.layers:
                for cache in layer.cache:
                    cache[dst, :count].copy_(cache[src, :count])
                    cache[src, :count].zero_()

    @torch.inference_mode()
    def finish(self, trial: Trial, *, stopped: Callable[[], bool] | None = None) -> Result | None:
        """Expose only a settled batch. Stale replies cannot touch physical KV."""
        if self.current and trial.ticket == self.current.ticket and trial is not self.current:
            raise ValueError("unrecognized trial for live ticket")
        decision = self.verifier.done(trial.ticket, trial.target)
        if decision.status == "stale" and trial is not self.current:
            return None
        if trial is not self.current:
            raise RuntimeError("verifier accepted a stale ticket")

        grant = self.driver.prepare(self.row, decision, trial.target)
        end = len(self.history) + len(trial.draft)
        keep, accepted = decision.keep, decision.accepted
        cancelled = decision.status == "cancel"
        with torch.cuda.stream(self.model.stream):
            self._clear(trial.pages, keep, end)
            self._promote(trial, grant, keep)
            self.model.stream.synchronize()
            if not cancelled and stopped is not None and stopped():
                if not self.driver.cancel(self.rid):
                    raise RuntimeError("late speculative cancellation refused")
                # The source scratch range is clean. Wipe the private pending
                # suffix and any promoted destinations before dropping pins.
                destinations = (*self.row.pages, *grant.destinations)
                self._clear(destinations, trial.base, keep)
                self.model.stream.synchronize()
                keep, accepted, cancelled = trial.base, 0, True

        reason, left, tokens = self.driver.acknowledge(
            self.row, grant, cleared=keep, end=end, quiescent=True,
        )
        expected = decision.emitted
        if cancelled:
            expected, terminal = (), "cancelled"
        elif expected[-1] in self.driver.eos:
            expected, terminal = expected[:-1], "stop"
        else:
            terminal = "length" if len(expected) == self.remaining else ""
        if (
            reason != terminal or expected != tokens
            or left != (0 if terminal else self.remaining - len(expected))
        ):
            raise RuntimeError("scheduler and verifier diverged")
        self.history.extend(tokens)
        self.remaining = left
        self.current = None
        return Result(tokens, accepted, keep, reason)


@contextmanager
def open_decoder(model: Qwen, scheduler: str, spec: str, width: int = 4) -> Iterator[Decoder]:
    if not 1 <= width <= 256:
        raise ValueError("draft width must be between 1 and 256")
    pool = model.num_pages - (width + model.page_size - 1) // model.page_size
    with closing(SpecDriver(scheduler, pool, model.page_size, 1, model.max_context)) as driver:
        with Verifier(spec) as verifier:
            yield Decoder(model, driver, verifier, width)
