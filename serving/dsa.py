"""PyTorch CUDA reference for the DSA indexer. No fused sparse attention kernel."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.profiler import record_function

WIDTH, ROTARY, BUDGET, PAGE = 128, 64, 2048, 64


@dataclass(frozen=True)
class Profile:
    tag: int
    hidden: int
    rank: int
    heads: int
    eps: float
    theta: int


PROFILES = {
    "deepseek-v3.2": Profile(1, 7168, 1536, 64, 1e-6, 10_000),
    "glm-5": Profile(2, 6144, 2048, 32, 1e-5, 1_000_000),
    "glm-5.1": Profile(3, 6144, 2048, 32, 1e-5, 1_000_000),
    "glm-5.2": Profile(4, 6144, 2048, 32, 1e-5, 8_000_000),
    "glm-5.3": Profile(5, 6144, 2048, 32, 1e-5, 8_000_000),
}


def rotate(x, positions, cfg):
    i = torch.arange(ROTARY // 2, device=x.device, dtype=torch.float64)
    freq = cfg.theta ** (-i / (ROTARY // 2))
    interleaved = cfg.tag != 1
    if not interleaved:
        def boundary(rotations):
            return (ROTARY / 2) * math.log(4096 / (rotations * math.tau)) / math.log(cfg.theta)

        lo, hi = math.floor(boundary(32)), math.ceil(boundary(1))
        ramp = ((i - lo) / (hi - lo)).clamp(0, 1)
        freq = freq * (1 - ramp) + freq / 40 * ramp
    phase = positions[:, None, None] * freq
    cos, sin = phase.cos().float(), phase.sin().float()
    head, tail = x.float().split((ROTARY, WIDTH - ROTARY), -1)
    if interleaved:
        a, b = head[..., ::2], head[..., 1::2]
    else:
        a, b = head.chunk(2, -1)
    left, right = a * cos - b * sin, a * sin + b * cos
    rotated = (torch.stack((left, right), -1).flatten(-2) if interleaved
               else torch.cat((left, right), -1))
    return torch.cat((rotated, tail), -1).to(x.dtype)


def encode(x):
    """Normalized Walsh-Hadamard transform followed by E4M3 codes and power-of-two scales."""
    y = x.float()
    stride = 1
    while stride < WIDTH:
        a, b = y.reshape(-1, 2, stride).unbind(1)
        y = torch.stack((a + b, a - b), 1)
        stride *= 2
    y = (y.reshape_as(x) / math.sqrt(WIDTH)).to(x.dtype).float()
    step = (y.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448).log2().ceil().exp2()
    return (y / step).clamp(-448, 448).to(torch.float8_e4m3fn), step


@dataclass(frozen=True)
class Selection:
    model: int
    lineage: int
    ticket: int
    start: int
    layer: int
    logical: torch.Tensor

    def consume(self, model, lineage, ticket, start, end, layer, cancelled=False):
        # Test adapter only. The checked protocol additionally fences physical generations.
        if cancelled or (model, lineage, ticket, start) != (
                self.model, self.lineage, self.ticket, self.start):
            raise ValueError("stale selection")
        if end <= start or self.logical.shape != (end - start, min(BUDGET, end)):
            raise ValueError("stale selection extent")
        depth = 61 if model == 1 else 78
        if model not in (1, 2, 3, 4, 5) or not 0 <= layer < depth:
            raise ValueError("unknown DSA layer")
        source = layer if model < 4 or layer < 2 else 2 + 4 * ((layer - 2) // 4)
        if self.layer != source:
            raise ValueError("wrong DSA producer")
        return self.logical


class Indexer:
    def __init__(self, cfg, weights, pages):
        self.cfg, self.w = cfg, weights
        self.quantized = cfg.tag == 1
        dtype = torch.uint8 if self.quantized else torch.bfloat16
        self.cache = torch.full((pages, PAGE, WIDTH), 127 if self.quantized else torch.nan,
                                dtype=dtype, device="cuda")
        self.scales = (torch.full((pages, PAGE, 1), torch.nan, device="cuda")
                       if self.quantized else None)

    def forward(self, row, x, slots):
        cfg, w = self.cfg, self.w
        end = row.start + len(x)
        if not x.is_cuda or x.dtype != torch.bfloat16 or x.shape != (len(row.tokens), cfg.hidden):
            raise ValueError("invalid CUDA hidden states")
        if len(slots) != (end + PAGE - 1) // PAGE or len(set(slots)) != len(slots):
            raise ValueError("invalid page table")
        positions = torch.arange(row.start, end, device=x.device)
        with record_function("dsa/q_a"):
            qr = F.linear(x, w["qa"])
        qr = F.rms_norm(qr.float(), (cfg.rank,), w["gain"], cfg.eps).to(x.dtype)
        with record_function("dsa/q_b"):
            q = F.linear(qr, w["qb"]).view(len(x), cfg.heads, WIDTH)
        with record_function("dsa/k"):
            k = F.linear(x, w["key"])
        k = F.layer_norm(k.float(), (WIDTH,), w["scale"], w["bias"], 1e-6).to(x.dtype)
        with record_function("dsa/weight"):
            weights = F.linear(x.float(), w["heads"]) / math.sqrt(cfg.heads)
        with record_function("dsa/rope"):
            q = rotate(q, positions, cfg)
            k = rotate(k[:, None], positions, cfg)[:, 0]
        if self.quantized:
            with record_function("dsa/encode"):
                qcode, qs = encode(q)
                q = qcode.float() * qs
                code, scale = encode(k)
                k = code.view(torch.uint8)

        ids = torch.tensor(slots, device=x.device)
        logical = torch.arange(end, device=x.device)
        physical = ids[logical // PAGE] * PAGE + logical % PAGE
        with record_function("dsa/store"):
            self.cache.flatten(0, 1).index_copy_(0, physical[row.start:], k)
            if self.quantized:
                self.scales.flatten(0, 1).index_copy_(0, physical[row.start:], scale)
        with record_function("dsa/gather"):
            keys = self.cache.flatten(0, 1).index_select(0, physical)
            if self.quantized:
                ks = self.scales.flatten(0, 1).index_select(0, physical)
                keys = keys.view(torch.float8_e4m3fn).float() * ks

        with record_function("dsa/dots"):
            dots = torch.mm(q.float().flatten(0, 1), keys.float().T)
        activations = dots.relu_().view(len(x), cfg.heads, end)
        with record_function("dsa/reduce"):
            scores = torch.bmm(weights[:, None], activations).squeeze(1) / math.sqrt(WIDTH)
        with record_function("dsa/mask"):
            scores.masked_fill_(logical[None] > positions[:, None], -torch.inf)
        with record_function("dsa/topk"):
            values, indices = torch.topk(scores, min(BUDGET, end), sorted=True)
        picks = indices.masked_fill(torch.isneginf(values), -1)
        return Selection(cfg.tag, row.rid, row.ticket, row.start, 2, picks), scores, q, keys, weights
