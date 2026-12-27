"""BF16 TP2 feed-forward partials. Select the rank device before importing SGLang."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts_impl


@dataclass(frozen=True)
class Layout:
    width: int
    inner: int
    experts: int = 0  # Zero selects an ordinary dense FFN.
    topk: int = 0
    activation: str = "swiglu"
    score: str = "softmax"
    groups: int = 1
    keep: int = 1
    correction: bool = False
    renorm: bool = True
    scale: float = 1.0
    shared: int = 0
    shared_gate: bool = False

    def __post_init__(self):
        sizes = self.width, self.inner, self.experts, self.topk, self.groups, self.keep, self.shared
        if any(type(size) is not int or size < 0 for size in sizes):
            raise ValueError("invalid FFN dimensions")
        if any(type(flag) is not bool for flag in (self.correction, self.renorm, self.shared_gate)):
            raise ValueError("expected boolean routing flags")
        if not self.width or not self.inner or self.width % 16 or self.inner % 32 or self.shared % 32:
            raise ValueError("unaligned BF16 TP2 dimensions")
        if self.activation not in ("swiglu", "relu2") or self.score not in ("softmax", "sigmoid"):
            raise ValueError("unsupported activation or score")
        if not 1 <= self.keep <= self.groups or self.experts % self.groups:
            raise ValueError("invalid routing groups")
        if self.shared_gate and not self.shared:
            raise ValueError("missing shared expert")
        if type(self.scale) not in (float, int) or not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("invalid routed scale")
        if self.experts == 0:
            if self.topk or self.shared or self.correction or self.groups != 1 or self.scale != 1:
                raise ValueError("routing on a dense layer")
            return
        per_group = self.experts // self.groups
        if self.experts > 512 or not 1 <= self.topk <= per_group * self.keep:
            raise ValueError("invalid expert count or fanout")
        if self.correction and self.groups > 1 and per_group < 2:
            raise ValueError("corrected group scoring needs two experts per group")


class TP2FeedForward:
    """Takes rank-local projections and replicated router/gate. Caller owns the BF16 sum."""

    def __init__(self, layout, up, down, *, router=None, correction=None,
                 shared_up=None, shared_down=None, shared_gate=None):
        cfg = self.cfg = layout
        self.device = torch.device("cuda", torch.cuda.current_device())
        fields = 2 if cfg.activation == "swiglu" else 1
        leading = (cfg.experts,) if cfg.experts else ()

        def check(tensor, shape, dtype=torch.bfloat16):
            if shape is None:
                if tensor is not None:
                    raise ValueError("unexpected FFN weight")
                return None
            if (not isinstance(tensor, torch.Tensor) or tensor.device != self.device
                    or tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous()):
                raise ValueError(f"expected contiguous {dtype} {shape} on {self.device}")
            return tensor

        self.up = check(up, (*leading, fields * (cfg.inner // 2), cfg.width))
        self.down = check(down, (*leading, cfg.width, cfg.inner // 2))
        self.router = check(router, (cfg.experts, cfg.width) if cfg.experts else None)
        self.bias = check(correction, (cfg.experts,) if cfg.correction else None, torch.float32)
        self.shared_up = check(shared_up, (fields * (cfg.shared // 2), cfg.width) if cfg.shared else None)
        self.shared_down = check(shared_down, (cfg.width, cfg.shared // 2) if cfg.shared else None)
        self.gate = check(shared_gate, (1, cfg.width) if cfg.shared_gate else None)

    def _route(self, x):
        cfg = self.cfg
        logits = F.linear(x.float(), self.router.float())
        scores = logits.softmax(-1) if cfg.score == "softmax" else logits.sigmoid()
        choices = scores if self.bias is None else scores + self.bias
        if cfg.keep < cfg.groups:
            groups = choices.view(x.size(0), cfg.groups, -1)
            strength = (groups.amax(-1) if self.bias is None
                        else groups.topk(2, dim=-1).values.sum(-1))
            active = strength.topk(cfg.keep).indices
            valid = torch.zeros_like(strength, dtype=torch.bool).scatter_(1, active, True)
            choices = groups.masked_fill(~valid.unsqueeze(-1), -torch.inf).flatten(1)
        ids = choices.topk(cfg.topk).indices
        # Correction can change eligibility, never the weights of selected experts.
        weights = scores.gather(1, ids)
        if cfg.renorm:
            weights = weights / weights.sum(1, keepdim=True)
        return ids.int(), weights * cfg.scale

    def _mlp(self, x, up, down):
        y = F.linear(x, up)
        if self.cfg.activation == "relu2":
            return F.linear(F.relu(y).square(), down)
        gate, value = y.chunk(2, dim=-1)
        return F.linear(F.silu(gate) * value, down)

    def partial(self, x):
        cfg = self.cfg
        if (x.device != self.device or x.dtype != torch.bfloat16 or not x.is_contiguous()
                or x.ndim != 2 or not x.size(0) or x.size(1) != cfg.width):
            raise ValueError("expected nonempty contiguous BF16 rows on rank device")
        if not cfg.experts:
            return self._mlp(x, self.up, self.down), None
        ids, weights = self._route(x)
        gated = cfg.activation == "swiglu"
        outputs = fused_experts_impl(
            x, self.up, self.down, weights, ids, activation="silu" if gated else "relu2",
            is_gated=gated, no_combine=True,
        )
        y = outputs.float().sum(1).to(x.dtype)
        if cfg.shared:
            shared = self._mlp(x, self.shared_up, self.shared_down)
            if self.gate is not None:
                shared = shared * F.linear(x, self.gate).sigmoid()
            y = y + shared
        return y, (ids, weights)
