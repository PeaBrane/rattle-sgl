"""Dense CPU math oracle for the deterministic M*EME TP2 test fixture."""

from math import prod

import torch
from torch.nn import functional as F


WIDTH, VOCAB = 2688, 131072
SEED = 20261226
MASK = (1 << 32) - 1
BF16 = torch.bfloat16


def weight_at(indices, seed, scale):
    # Mask the low unsigned word before every logical right shift.
    bits = (indices + (seed * 0x9E3779B9 + SEED)) & MASK
    bits ^= bits >> 16
    bits = (bits * 0x7FEB352D) & MASK
    bits ^= bits >> 15
    bits = (bits * 0x846CA68B) & MASK
    bits ^= bits >> 16
    return ((bits >> 24).float() - 128).mul_(scale).to(BF16)


def weight(shape, seed, scale, *, offset=0):
    # Bound the integer generator's working set for the large projections.
    result = torch.empty(prod(shape), dtype=BF16)
    for start in range(0, result.numel(), 1 << 20):
        end = min(start + (1 << 20), result.numel())
        indices = torch.arange(offset + start, offset + end, dtype=torch.int64)
        result[start:end] = weight_at(indices, seed, scale)
    return result.reshape(shape)


def rms(x):
    x = x.float()
    return F.rms_norm(x, (x.size(-1),), eps=1e-5).to(BF16)


def linear(x, w):
    return F.linear(x.float(), w.float()).to(BF16)


def mamba(x, *, layer_seed, rank):
    steps = x.size(0)
    seed = layer_seed + 100 * rank
    gate, raw, dt = linear(x, weight((5152, WIDTH), seed, 1 / 4096)).split((2048, 3072, 32), -1)
    taps = weight((3072, 4), seed + 1, 1 / 128)
    bias = weight((3072,), seed + 2, 1 / 2048)
    raw = F.pad(raw.T[None].float(), (3, 0))
    mixed = F.conv1d(raw, taps.float()[:, None], bias.float(), groups=3072)[0].T
    u, b, c = F.silu(mixed).to(BF16).float().split((2048, 512, 512), -1)
    u = u.reshape(steps, 32, 64)
    b = b.reshape(steps, 4, 128).repeat_interleave(8, dim=1)
    c = c.reshape(steps, 4, 128).repeat_interleave(8, dim=1)
    head = slice(32 * rank, 32 * (rank + 1))
    delta = F.softplus(dt.float() + torch.linspace(-4.5, -3.5, 64)[head])
    decay = (delta * -torch.linspace(0.5, 2, 64)[head]).exp()
    state = torch.zeros(32, 64, 128)
    scan = torch.empty_like(u, dtype=BF16)
    for t in range(steps):
        step = delta[t, :, None] * u[t]
        state = decay[t, :, None, None] * state + step[..., None] * b[t, :, None, :]
        scan[t] = (state * c[t, :, None, :]).sum(-1) + u[t]
    gated = scan.reshape(steps, 2048).float() * F.silu(gate.float())
    hidden = rms(gated.reshape(-1, 512)).reshape(steps, 2048)
    return linear(hidden, weight((WIDTH, 2048), seed + 3, 1 / 32768))


def attention(x, *, layer_seed, rank):
    steps = x.size(0)
    seed = layer_seed + 100 * rank
    packed = linear(x, weight((2304, WIDTH), seed, 1 / 4096)).reshape(steps, 18, 128)
    q, k, v = packed.transpose(0, 1).float().split((16, 1, 1), dim=0)
    scores = (q @ k.mT) * 128**-0.5
    causal = torch.ones(steps, steps, dtype=torch.bool).triu(1)
    context = scores.masked_fill(causal, -torch.inf).softmax(-1) @ v
    hidden = context.to(BF16).transpose(0, 1).reshape(steps, 2048)
    return linear(hidden, weight((WIDTH, 2048), seed + 1, 1 / 32768))


def mlp(x, seed, hidden, offset=0):
    size = hidden * WIDTH
    projected = linear(x, weight((hidden, WIDTH), seed, 1 / 4096, offset=offset * size))
    activated = projected.float().relu().square().to(BF16)
    return linear(activated, weight((WIDTH, hidden), seed + 1, 1 / 65536, offset=offset * size))


def router(x, seed):
    w = weight((128, WIDTH), seed, 1 / 131072)
    w[:, :128].diagonal().add_(0.5)
    scores = F.linear(x.float(), w.float()).sigmoid()
    correction = weight((128,), seed + 1, 1 / 16384).float()
    experts = (scores + correction).argsort(dim=-1, descending=True, stable=True)[:, :6]
    selected = scores.gather(1, experts)
    return experts, 2.5 * selected / selected.sum(1, keepdim=True)


def moe(x, *, layer_seed, rank, experts, coefficients):
    seed = layer_seed + 100 * rank
    routed = torch.zeros_like(x, dtype=torch.float32)
    for expert in experts.unique().tolist():
        rows, choices = torch.where(experts == expert)
        values = mlp(x[rows], seed + 2, 928, offset=expert)
        routed.index_add_(0, rows, values.float() * coefficients[rows, choices, None])
    return mlp(x, seed + 4, 1856) + routed.to(BF16)


def lm_head(x):
    pieces = []
    for rank in (0, 1):
        # Evaluate both vocabulary shards without materializing the full head.
        for start in range(0, VOCAB // 2, 2048):
            w = weight((2048, WIDTH), 2 + rank * 100, 1 / 4096, offset=start * WIDTH)
            pieces.append(linear(x, w))
    return torch.cat(pieces, dim=-1).float()


@torch.no_grad()
def logits(history, positions):
    """Recompute the complete history without pages or recurrent checkpoints."""
    ids = torch.tensor(history, dtype=torch.long)
    columns = torch.arange(WIDTH)
    x = weight_at(ids[:, None] * WIDTH + columns, 1, 1 / 64)
    x[:, :128] = 0
    x.scatter_(1, (ids[:, None] + 19 * torch.arange(6)) % 128, 5.0)
    for kind, seed in zip("M*EME", (10, 20, 30, 40, 50), strict=True):
        normalized = rms(x)
        if kind == "E":
            experts, coefficients = router(normalized, seed)
            partials = [moe(normalized, layer_seed=seed, rank=rank,
                            experts=experts, coefficients=coefficients) for rank in (0, 1)]
        else:
            block = mamba if kind == "M" else attention
            partials = [block(normalized, layer_seed=seed, rank=rank) for rank in (0, 1)]
        x = x + (partials[0] + partials[1])
    return lm_head(rms(x[positions]))


def read_logits(blob, rows):
    rank_major = torch.frombuffer(bytearray(blob), dtype=BF16).reshape(2, rows, VOCAB // 2)
    return rank_major.transpose(0, 1).reshape(rows, VOCAB).float()


def check_logits(observed, expected, sampled):
    assert observed.shape == expected.shape == (VOCAB,), observed.shape
    assert observed.isfinite().all() and expected.isfinite().all(), "non-finite logits"
    predicted = int(observed.argmax())
    assert predicted == sampled, (predicted, sampled)
    diff = observed - expected
    relative = float(diff.norm() / expected.norm())
    gap = float(expected.max() - expected[sampled])
    assert relative <= 0.025 and gap <= 0.1, (relative, gap, sampled, int(expected.argmax()))
    return {"max_rel_l2": relative, "max_abs": float(diff.abs().max()),
            "gap": gap, "token": sampled, "reference": int(expected.argmax())}
