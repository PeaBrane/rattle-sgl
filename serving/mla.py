"""One BF16 MLA attention layer over scheduler-owned pages, TP1 only."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from flashinfer.mla import BatchMLAPagedAttentionWrapper

from serving.driver import Row

LATENT, ROPE = 512, 64
DTYPE = torch.bfloat16


@dataclass(frozen=True, slots=True)
class MLAConfig:
    """Interleaved RoPE or DeepSeek YaRN with mscale = mscale_all_dim = 1."""

    hidden: int
    heads: int
    q_rank: int
    nope: int
    value: int
    eps: float
    max_positions: int
    theta: float
    factor: float = 1
    beta_fast: float = 32
    beta_slow: float = 1
    original_positions: int = 4096

    def __post_init__(self):
        sizes = (self.hidden, self.heads, self.q_rank, self.nope, self.value,
                 self.max_positions, self.original_positions)
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("invalid MLA dimensions")
        if not all(map(math.isfinite, (self.eps, self.theta, self.factor,
                                       self.beta_fast, self.beta_slow))):
            raise ValueError("nonfinite MLA parameter")
        if self.theta <= 1 or self.factor < 1 or self.eps <= 0 or not self.beta_fast >= self.beta_slow > 0:
            raise ValueError("invalid MLA scaling")

    @property
    def scale(self) -> float:
        # The factor applies before absorption. RoPE magnitude is unchanged
        # because both YaRN mscale coefficients are identical in these models.
        return (1 + 0.1 * math.log(self.factor)) ** 2 / math.sqrt(self.nope + ROPE)

    def frequencies(self, device: torch.device) -> torch.Tensor:
        pairs = torch.arange(ROPE // 2, device=device, dtype=torch.float32)
        base = self.theta ** (pairs * (2 / ROPE))
        if self.factor == 1:
            return 1 / base

        def correction(turns: float) -> float:
            return ROPE * math.log(self.original_positions / (math.tau * turns)) / (2 * math.log(self.theta))

        lo = max(0, math.floor(correction(self.beta_fast)))
        hi = min(ROPE - 1, math.ceil(correction(self.beta_slow)))
        ramp = ((pairs - lo) / max(hi - lo, 0.001)).clamp(0, 1)
        return (1 - ramp) / base + ramp / (base * self.factor)

    def weight_shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            "q_a_proj.weight": (self.q_rank, self.hidden),
            "q_a_layernorm.weight": (self.q_rank,),
            "q_b_proj.weight": (self.heads * (self.nope + ROPE), self.q_rank),
            "kv_a_proj_with_mqa.weight": (LATENT + ROPE, self.hidden),
            "kv_a_layernorm.weight": (LATENT,),
            "kv_b_proj.weight": (self.heads * (self.nope + self.value), LATENT),
            "o_proj.weight": (self.hidden, self.heads * self.value),
        }


DEEPSEEK_V3 = MLAConfig(7168, 128, 1536, 128, 128, 1e-6, 163840, 10000, factor=40)
DEEPSEEK_R1 = DEEPSEEK_V3
KIMI_K2 = MLAConfig(7168, 64, 1536, 128, 128, 1e-6, 131072, 50000, factor=32, beta_fast=1)
GLM_47_FLASH = MLAConfig(2048, 20, 768, 192, 256, 1e-5, 202752, 1000000)

# Legacy post-RoPE entry point defaults to the V3 projection geometry.
HEADS, NOPE, VALUE, SCALE = DEEPSEEK_V3.heads, DEEPSEEK_V3.nope, DEEPSEEK_V3.value, DEEPSEEK_V3.scale


class PagedMLA:
    """Serial TP1 execution. The caller pins the prefix and fences completion.

    Inputs are post-RoPE queries and packed [normalized latent, rotary key].
    The output stops before the model's final attention output projection.
    """

    def __init__(self, wkv_b: torch.Tensor, num_pages: int, page_size: int, *,
                 config: MLAConfig = DEEPSEEK_V3):
        self.config = config
        if wkv_b.shape != config.weight_shapes()["kv_b_proj.weight"]:
            raise ValueError("bad MLA KV up-projection dimensions")
        if not wkv_b.is_cuda or wkv_b.dtype != DTYPE:
            raise ValueError("expected CUDA BF16 weights")
        if min(num_pages, page_size) <= 0:
            raise ValueError("invalid page geometry")
        self.wk, self.wv = wkv_b.reshape(config.heads, -1, LATENT).split((config.nope, config.value), 1)
        # One slot assignment and one physical lifetime for both components.
        self.cache = wkv_b.new_empty((num_pages, page_size, LATENT + ROPE))
        workspace = torch.empty(128 << 20, device=wkv_b.device, dtype=torch.uint8)
        self.attention = BatchMLAPagedAttentionWrapper(workspace, backend="fa2")

    def _plan(self, rows: list[Row]) -> torch.Tensor:
        capacity, width, _ = self.cache.shape
        qo, kv, indices, lengths, slots = [0], [0], [], [], []
        used, written = set(), set()
        for row in rows:
            end = row.start + len(row.tokens)
            pages = row.pages
            if row.start < 0 or not row.tokens or len(pages) != (end + width - 1) // width:
                raise ValueError(f"bad MLA span for request {row.rid}")
            if min(pages) < 0 or max(pages) >= capacity or len(set(pages)) != len(pages):
                raise ValueError(f"bad MLA page table for request {row.rid}")
            writes = pages[row.start // width:]
            if not used.isdisjoint(writes) or not written.isdisjoint(pages):
                raise ValueError(f"shared writable MLA page for request {row.rid}")
            used.update(pages)
            written.update(writes)
            slots.extend(pages[i // width] * width + i % width for i in range(row.start, end))
            qo.append(len(slots))
            indices.extend(pages)
            kv.append(len(indices))
            lengths.append(end)

        # FlashInfer 0.5.3 plans on host. KV offsets count pages, lengths count tokens.
        metadata = [torch.tensor(x, dtype=torch.int32, device="cpu")
                    for x in (qo, kv, indices, lengths)]
        self.attention.plan(*metadata, self.config.heads, LATENT, ROPE, width, causal=True,
                            sm_scale=self.config.scale, q_data_type=DTYPE, kv_data_type=DTYPE)
        return torch.tensor(slots, dtype=torch.long, device=self.cache.device)

    @torch.no_grad()
    def forward(self, rows: list[Row], query: torch.Tensor,
                packed_kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        count = sum(len(row.tokens) for row in rows)
        if not rows or query.shape != (count, self.config.heads, self.config.nope + ROPE):
            raise ValueError("bad MLA query shape")
        if packed_kv.shape != (count, LATENT + ROPE):
            raise ValueError("bad packed MLA KV shape")
        if any(t.device != self.cache.device or t.dtype != DTYPE for t in (query, packed_kv)):
            raise ValueError("MLA input device or dtype mismatch")
        slots = self._plan(rows)
        q, q_pe = query.split((self.config.nope, ROPE), -1)
        absorbed = torch.einsum("thd,hdc->thc", q, self.wk).contiguous()
        self.cache.flatten(0, 1).index_copy_(0, slots, packed_kv)
        ckv, kpe = self.cache.split((LATENT, ROPE), -1)
        latent = self.attention.run(absorbed, q_pe.contiguous(), ckv, kpe)
        values = torch.einsum("thc,hdc->thd", latent, self.wv)
        return latent, values


class ProjectedMLA:
    """Bias-free attention from pre-normalized hidden states to the residual update.

    Weights are one self_attn state dict in BF16. The caller owns request
    lifetime, position lineage and page pinning across asynchronous GPU use.
    """

    def __init__(self, config: MLAConfig, weights: Mapping[str, torch.Tensor],
                 num_pages: int, page_size: int):
        shapes = config.weight_shapes()
        if weights.keys() != shapes.keys():
            raise ValueError("expected one complete MLA self_attn state dict")
        self.weights = dict(weights)
        device = self.weights["kv_b_proj.weight"].device
        for key, shape in shapes.items():
            w = self.weights[key]
            if w.shape != shape or w.device != device or w.dtype != DTYPE or not w.is_cuda:
                raise ValueError(f"invalid MLA weight {key}, expected {shape} on {device} in {DTYPE}")
        self.config = config
        self.freq = config.frequencies(device)
        self.paged = PagedMLA(self.weights["kv_b_proj.weight"], num_pages, page_size, config=config)

    @torch.no_grad()
    def project(self, rows: list[Row], hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cfg, w = self.config, self.weights
        positions = []
        for row in rows:
            end = row.start + len(row.tokens)
            if not row.tokens or row.start < 0 or end > cfg.max_positions:
                raise ValueError(f"invalid MLA positions for request {row.rid}")
            positions.extend(range(row.start, end))
        if not rows or hidden.shape != (len(positions), cfg.hidden):
            raise ValueError("bad MLA hidden shape")
        if hidden.dtype != DTYPE or hidden.device != self.freq.device:
            raise ValueError("MLA hidden device or dtype mismatch")
        pos = torch.tensor(positions, device=hidden.device, dtype=torch.float32)
        phase = torch.outer(pos, self.freq).unsqueeze(1)
        cos, sin = phase.cos(), phase.sin()

        def rotate(x):
            a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
            return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(DTYPE)

        def norm(x, gain):
            return F.rms_norm(x.float(), gain.shape, gain.float(), cfg.eps).to(DTYPE)

        q = norm(F.linear(hidden, w["q_a_proj.weight"]), w["q_a_layernorm.weight"])
        q = F.linear(q, w["q_b_proj.weight"]).view(len(pos), cfg.heads, -1)
        q_nope, q_pe = q.split((cfg.nope, ROPE), -1)
        kv, k_pe = F.linear(hidden, w["kv_a_proj_with_mqa.weight"]).split((LATENT, ROPE), -1)
        kv = norm(kv, w["kv_a_layernorm.weight"])
        return (torch.cat((q_nope, rotate(q_pe)), -1),
                torch.cat((kv, rotate(k_pe.unsqueeze(1)).squeeze(1)), -1))

    @torch.no_grad()
    def forward(self, rows: list[Row], hidden: torch.Tensor) -> torch.Tensor:
        query, kv = self.project(rows, hidden)
        _, values = self.paged.forward(rows, query, kv)
        return F.linear(values.flatten(1), self.weights["o_proj.weight"])
