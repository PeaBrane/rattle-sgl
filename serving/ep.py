"""Single-flight EP2 controller adapter and BF16 ReLU² expert worker."""

import subprocess
from dataclasses import astuple, dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from serving.ranks import Divergence


ZERO = (0, 0, 0, 0)


def ports(matrix, rank, ordinal):
    row = matrix[rank * 2:rank * 2 + 2]
    column = matrix[rank::2]
    return row + column if ordinal == 0 else column + row


class ExpertLeader:
    """One caller on rank zero. Any unexpected reply permanently fences the caller."""

    def __init__(self, binary, epoch):
        self.proc = subprocess.Popen(
            [Path(binary).resolve()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="ascii", bufsize=1,
        )
        self.proc.stdin.write(f"ep {epoch}\n")
        self.state = (epoch, 0, 0, 0, 0, 4, 4, 0, 2, *ZERO)
        self.history = []
        self.fenced = False

    def close(self):
        with self.proc:
            self.proc.stdin.close()
            if self.proc.wait():
                raise ChildProcessError(f"EP gate exited {self.proc.returncode}")

    def command(self, plan, op, rank=0, ordinal=0, counts=ZERO, *, quiet=False, reject=False):
        if self.fenced:
            raise Divergence("EP gate fenced")
        self.fenced = True
        message = (op, rank, *astuple(plan), ordinal, *counts, int(quiet))
        if len(message) != 12 or any(type(v) is not int or not 0 <= v < 2**64 for v in message):
            raise Divergence("invalid EP command")
        self.proc.stdin.write(" ".join(map(str, message)) + "\n")
        reply = tuple(map(int, self.proc.stdout.readline().split()))
        if len(reply) != 14 or reply[0] != int(not reject):
            raise Divergence(f"unexpected EP reply {message} -> {reply}")
        state = reply[1:]
        if reject:
            if state != self.state:
                raise Divergence("rejection changed EP state")
        else:
            expected = counts if op == 0 else self.state[9:]
            if state == self.state or state[:4] != astuple(plan) or state[9:] != expected:
                raise Divergence("EP identity or layout changed")
        self.state = state
        self.history.append((message, reply))
        self.fenced = False
        return state


@dataclass(frozen=True)
class Assignment:
    source: int
    owner: int
    row: int
    slot: int
    expert: int


def assignments(sources, ids, experts):
    """Return one immutable token-major assignment per routed slot."""
    jobs = []
    counts = [0] * 4
    for row, (source, choices) in enumerate(zip(sources, ids, strict=True)):
        if source not in (0, 1) or len(set(choices)) != len(choices):
            raise Divergence("invalid source or duplicate route")
        for slot, expert in enumerate(choices):
            if not 0 <= expert < experts:
                raise Divergence("expert out of range")
            owner = expert // (experts // 2)
            counts[2 * source + owner] += 1
            jobs.append(Assignment(source, owner, row, slot, expert))
    return tuple(jobs), tuple(counts)


class Exchange:
    """One assignment per transport row. Metadata travels in the agreed control plan."""

    def __init__(self, rank, jobs, matrix, x, sources, weights, cfg):
        self.rank = rank
        self.matrix = matrix
        self.width = cfg.width
        self.local_ids = [i for i, owner in enumerate(sources) if owner == rank]
        self.outbound = sorted((j for j in jobs if j.source == rank), key=lambda j: j.owner)
        self.inbound = sorted((j for j in jobs if j.owner == rank), key=lambda j: j.source)

        def index(values):
            return torch.tensor(values, device=x.device, dtype=torch.long)

        # The reverse all-to-all restores outbound order, not token/slot order.
        order = sorted(range(len(self.outbound)),
                       key=lambda i: (self.outbound[i].row, self.outbound[i].slot))
        positions = [(self.outbound[i].row, self.outbound[i].slot) for i in order]
        if positions != [(row, k) for row in self.local_ids for k in range(cfg.topk)]:
            raise Divergence("incomplete inverse routing")
        self.inverse = index(order)
        local = index(self.local_ids)
        self.source_x = x.index_select(0, local)
        self.weights = weights.index_select(0, local)
        self.send = x.index_select(0, index([j.row for j in self.outbound]))
        self.expected = x.index_select(0, index([j.row for j in self.inbound]))
        base = rank * (cfg.experts // 2)
        self.expert_ids = torch.tensor([j.expert - base for j in self.inbound],
                                       dtype=torch.int32, device=x.device).view(-1, 1)
        self.recv = torch.empty_like(self.expected)
        self.back = torch.empty_like(self.send)

    def valid(self, tensor, output, ordinal):
        split = ports(self.matrix, self.rank, ordinal)
        return all(
            t.shape == (n, self.width) and t.dtype == torch.bfloat16 and t.is_cuda
            and t.device.index == self.rank and t.is_contiguous()
            for t, n in ((tensor, sum(split[:2])), (output, sum(split[2:])))
        )

    def enqueue(self, tensor, output, ordinal):
        split = ports(self.matrix, self.rank, ordinal)
        return dist.all_to_all_single(output, tensor, output_split_sizes=list(split[2:]),
                                      input_split_sizes=list(split[:2]), async_op=True)

    def restore(self):
        slots = self.back.index_select(0, self.inverse)
        return slots.view(len(self.local_ids), self.weights.shape[1], self.width)


class ExpertShard:
    """Nemotron-style contiguous expert placement. Shared expert is source-local."""

    def __init__(self, cfg, up, down, shared, router, bias):
        if (cfg.activation != "relu2" or cfg.score != "sigmoid" or cfg.groups != 1
                or not cfg.renorm or not cfg.correction or cfg.experts % 2 or cfg.shared_gate):
            raise ValueError("unsupported EP layout")
        device = torch.device("cuda", torch.cuda.current_device())
        for tensor, shape in (
            (up, (cfg.experts // 2, cfg.inner, cfg.width)),
            (down, (cfg.experts // 2, cfg.width, cfg.inner)),
            (shared[0], (cfg.shared, cfg.width)), (shared[1], (cfg.width, cfg.shared)),
            (router, (cfg.experts, cfg.width)), (bias, (cfg.experts,)),
        ):
            dtype = torch.float32 if tensor is bias else torch.bfloat16
            if (tensor.shape != shape or tensor.device != device or tensor.dtype != dtype
                    or not tensor.is_contiguous()):
                raise ValueError(f"expected contiguous {dtype} {shape} on {device}")
        self.cfg, self.router, self.bias = cfg, router, bias
        self.up, self.down, self.shared = up, down, shared

    def route(self, x):
        scores = F.linear(x.float(), self.router.float()).sigmoid()
        choices = (scores + self.bias).topk(self.cfg.topk).indices
        selected = scores.gather(1, choices)
        return choices, F.normalize(selected, p=1, dim=-1) * self.cfg.scale

    def run(self, exchange):
        if not exchange.inbound:
            return torch.empty_like(exchange.recv)
        # Import only after CUDA rank selection and SGLang configuration.
        from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts_impl

        unit = torch.ones_like(exchange.expert_ids, dtype=torch.float32)
        values = fused_experts_impl(exchange.recv, self.up, self.down, unit,
                                    exchange.expert_ids, activation="relu2",
                                    is_gated=False, no_combine=True)
        if values.shape != (len(exchange.inbound), 1, self.cfg.width):
            raise Divergence("unexpected expert output")
        return values[:, 0].contiguous()

    def combine(self, exchange):
        slots = exchange.restore()
        if not exchange.local_ids:
            return exchange.source_x, slots
        routed = (slots.float() * exchange.weights[:, :, None]).sum(1).to(torch.bfloat16)
        up, down = self.shared
        shared = F.linear(F.relu(F.linear(exchange.source_x, up)).square(), down)
        return routed + shared, slots
