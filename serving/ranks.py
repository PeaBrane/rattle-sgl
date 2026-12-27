"""Single-flight TP2. Gloo carries trusted control messages, NCCL carries tensors."""

import hashlib
import json
from dataclasses import asdict
from typing import NamedTuple

import torch
import torch.distributed as dist

from protocols.ranks.adapter import Plan


class Divergence(RuntimeError):
    """Stop this team. Its outstanding pages cannot be reclaimed in process."""


class _Cancelled(Exception):
    pass


class Collective(NamedTuple):
    op: str
    layer: str
    shape: tuple[int, ...]
    dtype: str


def descriptor(rows, script):
    return json.dumps(([asdict(row) for row in rows], script), separators=(",", ":"))


class Team:
    """Rank zero alone owns the scheduler and the checked protocol state."""

    def __init__(self, group, driver, gate, epoch):
        self.rank = dist.get_rank()
        if (dist.get_world_size() != 2 or dist.get_backend() != "nccl"
                or dist.get_backend(group) != "gloo" or dist.get_world_size(group) != 2
                or torch.cuda.current_device() != self.rank):
            raise ValueError("requires local NCCL TP2 and a Gloo control group")
        self.group, self.driver, self.gate = group, driver, gate
        self.epoch, self.seq = epoch, 0
        self.active = False

    def leader(self, fn):
        message = [None]
        if self.rank == 0:
            try:
                message[0] = (True, fn())
            except Exception as exc:
                message[0] = (False, f"{type(exc).__name__}: {exc}")
        dist.broadcast_object_list(message, src=0, group=self.group)
        ok, value = message[0]
        if not ok:
            raise RuntimeError(f"TP leader failed: {value}")
        return value

    def _agree(self, *message):
        answers = [None, None]
        dist.all_gather_object(answers, message, group=self.group)
        if answers[0] != answers[1]:
            raise Divergence(f"rank disagreement at {message[0]}")

    def _both(self, name, *args, evidence=None):
        self._agree(name, self.plan, args, evidence)

        def advance():
            operation = getattr(self.gate, name)
            for rank in (0, 1):
                if not operation(self.plan, rank, *args):
                    raise Divergence(f"controller refused {name} rank {rank}")

        self.leader(advance)

    def _poll(self, issued):
        if not self.poll_cancel(issued):
            return False
        if not self.gate.cancel(self.plan):
            raise Divergence("controller refused cancellation")
        for row in self.rows:
            if not self.driver.cancel(row.rid):
                raise Divergence("scheduler refused cancellation")
        return True

    def _exchange(self, actual, tensor, output=None):
        index = len(self.completed)
        valid = (self.active and index < len(self.script) and actual == self.script[index]
                 and tensor.is_contiguous() and tensor.is_cuda and tensor.device.index == self.rank)
        if actual.op == "gather":
            valid = (valid and isinstance(output, torch.Tensor) and tensor.ndim > 0
                     and output.device == tensor.device and output.dtype == tensor.dtype
                     and output.is_contiguous()
                     and tuple(output.shape) == (2 * tensor.size(0), *tensor.shape[1:]))
        else:
            valid = valid and actual.op == "sum" and output is None
        self._agree("operand", self.plan, index, actual, valid)
        if not valid:
            raise Divergence(f"unexpected collective {index}")
        self._both("launch", index)
        if actual.op == "sum":
            work = dist.all_reduce(tensor, async_op=True)
        else:
            work = dist.all_gather_into_tensor(output, tensor, async_op=True)
        # Observe cancellation after both enqueue calls, before either completion ACK.
        self._agree("issued", self.plan, index)
        cancelled = self.leader(lambda: self._poll(index))
        work.wait()
        torch.cuda.synchronize()
        self._both("done", index)
        self.completed.append((actual.op, actual.layer, tensor.numel() * tensor.element_size()))
        if cancelled:
            raise _Cancelled

    def reduce(self, layer, tensor):
        self._exchange(Collective("sum", layer, tuple(tensor.shape), str(tensor.dtype)), tensor)

    def gather(self, layer, output, tensor):
        self._exchange(Collective("gather", layer, tuple(tensor.shape), str(tensor.dtype)),
                       tensor, output)

    def run(self, schedule, forward, poll_cancel=lambda issued: False):
        """Run one nonempty plan. Cancellation is whole-plan and leader-only.

        poll_cancel(None) runs before launch, poll_cancel(i) after enqueue of i.
        Any exception escaping run permanently fences the team and its scheduler.
        """
        if self.active:
            raise Divergence("previous plan still outstanding")
        self.active = True
        self.seq += 1
        self.poll_cancel = poll_cancel
        self.rows = self.leader(lambda: self.driver.plan())
        self.script = tuple(schedule(self.rows))
        content = descriptor(self.rows, self.script)
        tag = int.from_bytes(hashlib.blake2b(content.encode(), digest_size=8).digest(), "big") or 1
        self.plan = Plan(self.epoch, self.seq, tag, len(self.script))
        self.completed = []
        # Compare exact descriptors, including tickets and pages. A short tag alone
        # cannot establish equality of independently constructed plans.
        self._agree("proposal", self.plan, content)
        if not self.leader(lambda: self.gate.propose(self.plan)):
            raise Divergence("controller refused plan")
        self._both("ready")
        try:
            if self.leader(lambda: self._poll(None)):
                raise _Cancelled
            tokens = forward(self.rows, self)
            if (len(tokens) != len(self.rows) or len(self.completed) != len(self.script)
                    or any(type(t) is not int or not 0 <= t < 2**32 for t in tokens)):
                raise Divergence("incomplete forward")
            expected = "commit"
        except _Cancelled:
            tokens = [0] * len(self.rows)
            expected = "abort"
        if descriptor(self.rows, self.script) != content:
            raise Divergence("plan changed during execution")
        self._agree("finish", self.plan, expected, tokens, self.completed)
        decision = self.leader(lambda: self.gate.finish(self.plan))
        if decision != expected:
            raise Divergence("unexpected decision")
        self._agree("decision", self.plan, decision)
        events = self.leader(lambda: self.driver.complete(self.rows, tokens))
        for row, event in zip(self.rows, events, strict=True):
            if (event.rid != row.rid or event.reason == "stale"
                    or (event.reason == "cancelled") != (decision == "abort")):
                raise Divergence("unexpected scheduler completion")
        self._both("release", evidence=(decision, events))
        self.active = False
        return decision, events
