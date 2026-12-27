"""TP1 BF16 GQA over scheduler-owned pages. No model loading or request policy."""

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from flashinfer.norm import rmsnorm
from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
from flashinfer.rope import apply_rope_pos_ids_inplace

from serving.driver import Row

DTYPE = torch.bfloat16
HEAD_DIM = 128


@dataclass(frozen=True)
class Geometry:
    hidden: int
    heads: int
    kv_heads: int
    qk_norm: Literal["per_head", "per_layer"]
    rotary_dim: int
    theta: float
    eps: float
    max_context: int
    qkv_bias: bool = False

    def __post_init__(self):
        if min(self.hidden, self.kv_heads, self.heads, self.max_context) <= 0:
            raise ValueError("empty GQA dimension")
        if self.heads % self.kv_heads or self.rotary_dim not in (64, 128):
            raise ValueError("invalid GQA group or rotary width")
        if self.qk_norm not in ("per_head", "per_layer"):
            raise ValueError("invalid QK normalization axis")
        if not all(math.isfinite(x) and x > 0 for x in (self.theta, self.eps)):
            raise ValueError("invalid RoPE base or RMS epsilon")


@dataclass(frozen=True)
class Weights:
    qkv: torch.Tensor
    out: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    bias: torch.Tensor | None = None


class PagedGQA:
    """One attention block on the current CUDA stream, from normalized input to O.

    The caller supplies a current checked plan, pinned readable prefixes and exclusive
    writes. Wait for physical completion before completing tickets or recycling pages.
    """

    def __init__(self, cfg: Geometry, weights: Weights, num_pages: int, page_size: int):
        if min(num_pages, page_size) <= 0 or num_pages * page_size > 2**31 - 1:
            raise ValueError("invalid GQA page geometry")
        q, kv = cfg.heads * HEAD_DIM, cfg.kv_heads * HEAD_DIM
        qn, kn = (q, kv) if cfg.qk_norm == "per_layer" else (HEAD_DIM, HEAD_DIM)
        shapes = [(weights.qkv, (q + 2 * kv, cfg.hidden)), (weights.out, (cfg.hidden, q)),
                  (weights.q_norm, (qn,)), (weights.k_norm, (kn,))]
        if cfg.qkv_bias != (weights.bias is not None):
            raise ValueError("wrong projection bias for GQA geometry")
        if weights.bias is not None:
            shapes.append((weights.bias, (q + 2 * kv,)))
        device = torch.device("cuda", torch.cuda.current_device())
        for tensor, shape in shapes:
            if tensor.shape != shape or tensor.device != device or tensor.dtype != DTYPE:
                raise ValueError(f"expected CUDA BF16 GQA weight {shape}")
        self.cfg, self.weights = cfg, weights
        self.cache = weights.qkv.new_empty((2, num_pages, page_size, cfg.kv_heads, HEAD_DIM))
        workspace = torch.empty(128 << 20, dtype=torch.uint8, device=device)
        self.attention = BatchPrefillWithPagedKVCacheWrapper(workspace, backend="fa2")

    def _plan(self, rows: list[Row]):
        # Same NHD layout and host plan as Qwen._pack, with hidden states as input.
        _, capacity, width, _, _ = self.cache.shape
        qo, kv, indices, last = [0], [0], [], []
        positions, slots = [], []
        used, written = set(), set()
        for row in rows:
            end = row.start + len(row.tokens)
            if not row.tokens or row.start < 0 or end > self.cfg.max_context:
                raise ValueError(f"invalid span for {row.rid}")
            count = (end + width - 1) // width
            pages = row.pages[:count]
            if len(pages) != count or min(pages) < 0 or max(pages) >= capacity:
                raise ValueError(f"invalid page table for {row.rid}")
            writes = pages[row.start // width:]
            if len(set(pages)) != count or used.intersection(writes) or written.intersection(pages):
                raise ValueError(f"aliased writable page for {row.rid}")
            used.update(pages)
            written.update(writes)
            for p in range(row.start, end):
                positions.append(p)
                slots.append(pages[p // width] * width + p % width)
            qo.append(len(slots))
            indices.extend(pages)
            kv.append(len(indices))
            last.append((end - 1) % width + 1)
        metadata = [torch.tensor(x, dtype=torch.int32, device="cpu") for x in (qo, kv, indices, last)]
        self.attention.plan(*metadata, self.cfg.heads, self.cfg.kv_heads, HEAD_DIM, width,
                            causal=True, q_data_type=DTYPE, kv_data_type=DTYPE)
        return torch.tensor([positions, slots], dtype=torch.int32, device=self.cache.device).unbind()

    @torch.no_grad()
    def forward(self, rows: list[Row], hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cfg, w = self.cfg, self.weights
        n = sum(len(r.tokens) for r in rows)
        if not rows or hidden.shape != (n, cfg.hidden):
            raise ValueError("bad GQA input shape")
        if hidden.dtype != DTYPE or hidden.device != self.cache.device:
            raise ValueError("bad GQA input device or dtype")
        positions, slots = self._plan(rows)
        qkv = F.linear(hidden, w.qkv, w.bias).view(n, -1, HEAD_DIM)
        q, k, v = qkv.split((cfg.heads, cfg.kv_heads, cfg.kv_heads), dim=1)
        if cfg.qk_norm == "per_layer":
            # MiniMax normalizes each complete projection before splitting heads.
            q = rmsnorm(q.flatten(1), w.q_norm, cfg.eps).view_as(q)
            k = rmsnorm(k.flatten(1), w.k_norm, cfg.eps).view_as(k)
        else:
            q = rmsnorm(q, w.q_norm, cfg.eps)
            k = rmsnorm(k, w.k_norm, cfg.eps)
        apply_rope_pos_ids_inplace(q, k, positions, rotary_dim=cfg.rotary_dim,
                                  interleave=False, rope_theta=cfg.theta)
        key, value = self.cache.unbind()
        slots = slots.long()
        key.flatten(0, 1).index_copy_(0, slots, k)
        value.flatten(0, 1).index_copy_(0, slots, v)
        context = self.attention.run(q, (key, value))
        return F.linear(context.flatten(1), w.out), context
