"""Serial greedy Qwen verification with a private speculative KV window."""

from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace

import torch

from protocols.spec.adapter import Decision, Verifier
from serving.driver import Driver, Row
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

    def __init__(self, model: Qwen, driver: Driver, verifier: Verifier, width: int):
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

        row, = self.driver.plan()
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

    def _clear(self, trial: Trial, start: int) -> None:
        width = self.model.page_size
        end = len(self.history) + len(trial.draft)
        while start < end:
            index, offset = divmod(start, width)
            count = min(end - start, width - offset)
            for layer in self.model.layers:
                for cache in layer.cache:
                    cache[trial.pages[index], offset:offset + count].zero_()
            start += count
        self.model.stream.synchronize()

    def _promote(self, trial: Trial, row: Row, keep: int) -> None:
        width = self.model.page_size
        index, offset = divmod(row.start, width)
        src, dst = trial.pages[index], row.pages[index]
        if src == dst or offset:
            return
        if src < self.pool or dst >= self.pool:
            raise RuntimeError("invalid speculative page transfer")
        # The first accepted token in a new page obtains its destination
        # from sgl. Move only the accepted span before acknowledging it.
        count = min(width, keep - row.start)
        for layer in self.model.layers:
            for cache in layer.cache:
                cache[dst, :count].copy_(cache[src, :count])
                cache[src, :count].zero_()
        self.model.stream.synchronize()

    def _commit(self, trial: Trial, decision: Decision) -> Result:
        if (
            decision.keep != len(self.history) + decision.accepted
            or decision.accepted > len(trial.draft)
            or decision.emitted != trial.target[:decision.accepted + 1]
        ):
            raise RuntimeError("inconsistent verifier commit")
        self._clear(trial, decision.keep)
        row = self.row
        tokens = []
        for i, token in enumerate(decision.emitted):
            if i:
                row, = self.driver.plan()
                if row.start != len(self.history) + i - 1 or row.tokens != [trial.draft[i - 1]]:
                    raise RuntimeError("scheduler and speculative prefix diverged")
                self._promote(trial, row, decision.keep)
            event, = self.driver.complete([row], [token])
            if event.reason in ("cancelled", "stale") or (event.finished and i < decision.accepted):
                raise RuntimeError("unexpected scheduler retirement")
            if event.token is not None:
                tokens.append(event.token)
        self.history.extend(tokens)
        self.remaining = 0 if event.finished else self.remaining - len(tokens)
        return Result(tuple(tokens), decision.accepted, decision.keep, event.reason)

    @torch.inference_mode()
    def finish(self, trial: Trial) -> Result | None:
        """Ignore stale replies. Release tokens only after both controllers agree."""
        if self.current and trial.ticket == self.current.ticket and trial is not self.current:
            raise ValueError("unrecognized trial for live ticket")
        decision = self.verifier.done(trial.ticket, trial.target)
        if decision.status == "stale" and trial is not self.current:
            return None
        if trial is not self.current:
            raise RuntimeError("verifier accepted a stale ticket")
        with torch.cuda.stream(self.model.stream):
            if decision.status == "commit":
                result = self._commit(trial, decision)
            elif decision.status == "cancel" and decision.keep == trial.base:
                self._clear(trial, decision.keep)
                event, = self.driver.complete([self.row], [0])
                if event.reason != "cancelled":
                    raise RuntimeError("cancellation did not retire")
                self.remaining = 0
                result = Result((), 0, decision.keep, event.reason)
            else:
                raise RuntimeError(f"invalid verifier result: {decision.status}")
        self.current = None
        return result


@contextmanager
def open_decoder(model: Qwen, scheduler: str, spec: str, width: int = 4) -> Iterator[Decoder]:
    if not 1 <= width <= 256:
        raise ValueError("draft width must be between 1 and 256")
    pool = model.num_pages - (width + model.page_size - 1) // model.page_size
    with closing(Driver(scheduler, pool, model.page_size, 1, model.max_context)) as driver:
        with Verifier(spec) as verifier:
            yield Decoder(model, driver, verifier, width)
