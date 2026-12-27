"""Shortened Nemotron-H slice. Import after selecting the rank's CUDA device."""

import torch
import torch.nn.functional as F
from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
from sglang.srt.layers.attention.mamba.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from sglang.srt.layers.attention.mamba.ops import mamba_chunk_scan_combined, selective_state_update
from sglang.srt.layers.attention.mamba.ops.layernorm_gated import rms_norm_gated
from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts_impl

WIDTH, VOCAB = 2688, 131072
PAGE, PAGES, CHUNK = 16, 64, 128
DTYPE = torch.bfloat16
DEVICE = "cuda"


def noise(*shape, scale=1.0):
    return torch.randn(*shape, device=DEVICE, dtype=DTYPE).mul_(scale)


def norm(x):
    return F.rms_norm(x.float(), (x.size(-1),), eps=1e-5).to(DTYPE)


def shard(x, rank, axis=0):
    return x.chunk(2, dim=axis)[rank].contiguous()


def packed_shard(x, fields, rank):
    # A packed projection is sharded independently inside each output field.
    return torch.cat([shard(part, rank) for part in x.split(fields)])


class Mamba:
    def __init__(self, rank):
        self.rank = rank
        self.proj = noise(10304, WIDTH, scale=WIDTH**-0.5)
        self.conv = noise(6144, 4, scale=0.5)
        self.bias = noise(6144, scale=0.04)
        self.a = -torch.linspace(0.5, 2, 64, device=DEVICE)
        self.d = torch.ones(64, device=DEVICE)
        self.dt_bias = torch.linspace(-4.5, -3.5, 64, device=DEVICE)
        self.out = noise(WIDTH, 4096, scale=0.12 / 64)

        self.local_proj = packed_shard(self.proj, [4096, 4096, 1024, 1024, 64], rank)
        self.local_conv = packed_shard(self.conv, [4096, 1024, 1024], rank)
        self.local_bias = packed_shard(self.bias, [4096, 1024, 1024], rank)
        self.local_out = shard(self.out, rank, 1)
        self.gamma = torch.ones(2048, device=DEVICE, dtype=DTYPE)
        self.saved = {}

    def run(self, x, batch):
        n, t = batch.n, batch.t
        gate, raw, dt = F.linear(x, self.local_proj).split([2048, 3072, 32], -1)
        a, d, bias = (shard(p, self.rank) for p in (self.a, self.d, self.dt_bias))
        out = torch.empty((n * t, 32, 64), device=DEVICE, dtype=DTYPE)
        indices = torch.arange(n, device=DEVICE, dtype=torch.int32)
        if batch.start:
            # Copy before mutation. Two forks can read the same checkpoint.
            conv, state = (torch.stack(parts) for parts in zip(
                *(self.saved[key] for key in batch.before), strict=True
            ))
        else:
            conv = torch.zeros(n, 3072, 3, device=DEVICE, dtype=DTYPE)
            state = None
        if t == 1:
            mixed = causal_conv1d_update(
                raw, conv, self.local_conv, self.local_bias, "silu", conv_state_indices=indices
            )
        else:
            starts = torch.arange(n + 1, device=DEVICE, dtype=torch.int32) * t
            mixed = causal_conv1d_fn(
                raw.T, self.local_conv, self.local_bias, query_start_loc=starts,
                cache_indices=indices, conv_states=conv,
                has_initial_state=torch.full((n,), bool(batch.start), device=DEVICE),
            ).T
        u, b, c = mixed.split([2048, 512, 512], -1)
        u = u.view(-1, 32, 64)
        b, c = (z.view(-1, 4, 128) for z in (b, c))
        if t == 1:
            selective_state_update(
                state, u, dt.unsqueeze(-1).expand(-1, -1, 64),
                a[:, None, None].expand(-1, 64, 128), b, c, d[:, None].expand(-1, 64),
                dt_bias=bias[:, None].expand(-1, 64), dt_softplus=True,
                state_batch_indices=indices, out=out,
            )
        else:
            # A logical chunk starts at a sequence or physical chunk boundary.
            splits = sorted(set(range(0, n*t, t)) | set(range(0, n*t, CHUNK)))
            chunks = torch.tensor(splits, dtype=torch.int32, device=DEVICE)
            state = mamba_chunk_scan_combined(
                u[None], dt[None], a, b[None], c[None], chunk_size=CHUNK,
                D=d, dt_bias=bias, dt_softplus=True, initial_states=state,
                seq_idx=indices.repeat_interleave(t)[None], cu_seqlens=starts,
                chunk_indices=chunks // CHUNK, chunk_offsets=chunks % CHUNK,
                return_varlen_states=True, state_dtype=torch.float32, out=out[None],
            )
        if state.dtype != torch.float32 or state.shape != (n, 32, 64, 128):
            raise AssertionError(f"unexpected scan state {state.shape} {state.dtype}")
        self.saved.update(zip(batch.after, zip(conv, state, strict=True), strict=True))
        hidden = rms_norm_gated(
            out.flatten(1), self.gamma, None, gate, eps=1e-5, group_size=512,
            norm_before_gate=False,
        )
        return F.linear(hidden, self.local_out), {"conv": conv, "state": state, "scan": out}

    def reference(self, x, batch):
        n, s = batch.n, batch.end
        gate, raw, dt = F.linear(x, self.proj).split([4096, 6144, 64], -1)
        raw = raw.view(n, s, 6144).transpose(1, 2)
        mixed = F.conv1d(
            F.pad(raw.float(), (3, 0)), self.conv.float()[:, None], self.bias.float(), groups=6144
        )
        u, b, c = F.silu(mixed).to(DTYPE).float().transpose(1, 2).split([4096, 1024, 1024], -1)
        u = u.reshape(n, s, 64, 64)
        b, c = (z.reshape(n, s, 8, 128).repeat_interleave(8, 2) for z in (b, c))
        delta = F.softplus(dt.float().view(n, s, 64) + self.dt_bias)
        decay = torch.exp(delta * self.a)
        state = torch.zeros(n, 64, 64, 128, device=DEVICE)
        outputs = []
        for i in range(s):
            step = delta[:, i, :, None] * u[:, i]
            state = decay[:, i, :, None, None] * state + step[..., None] * b[:, i, :, None, :]
            outputs.append((state @ c[:, i, :, :, None]).squeeze(-1) + self.d[:, None] * u[:, i])
        scan = torch.stack(outputs, 1).to(DTYPE)
        gated = scan.reshape(-1, 4096).float() * F.silu(gate.float())
        hidden = norm(gated.view(-1, 512)).view(-1, 4096)
        conv = packed_shard(raw[:, :, -3:].transpose(0, 1), [4096, 1024, 1024], self.rank)
        return F.linear(hidden, self.out), {
            "conv": conv.transpose(0, 1), "state": shard(state, self.rank, 1),
            "scan": shard(scan[:, -batch.t:], self.rank, 2).flatten(0, 1),
        }


class Attention:
    def __init__(self, rank):
        self.rank = rank
        self.proj = noise(4608, WIDTH, scale=WIDTH**-0.5)
        self.local_proj = packed_shard(self.proj, [4096, 256, 256], rank)
        self.out = noise(WIDTH, 4096, scale=0.12 / 64)
        self.local_out = shard(self.out, rank, 1)
        self.kv = torch.full((2, PAGES, PAGE, 1, 128), torch.nan, device=DEVICE, dtype=DTYPE)
        self.wrapper = BatchPrefillWithPagedKVCacheWrapper(
            torch.zeros(128 << 20, device=DEVICE, dtype=torch.uint8), backend="fa2"
        )

    def run(self, x, batch):
        tables = torch.tensor([r.pages for r in batch.rows], dtype=torch.int32)
        offsets = torch.arange(batch.n + 1, dtype=torch.int32)
        self.wrapper.plan(
            offsets * batch.t, offsets * tables.size(1), tables.flatten(),
            torch.full((batch.n,), (batch.end - 1) % PAGE + 1, dtype=torch.int32),
            16, 1, 128, PAGE, causal=True, q_data_type=DTYPE, kv_data_type=DTYPE,
        )
        slots = (tables.long()[:, :, None] * PAGE + torch.arange(PAGE)).flatten(1)[:, :batch.end]
        slots = slots.cuda()
        q, k, v = F.linear(x, self.local_proj).view(-1, 18, 128).split([16, 1, 1], 1)
        flat = self.kv.flatten(1, 2)
        for cache, data in zip(flat, (k, v), strict=True):
            cache.index_copy_(0, slots[:, batch.start:].flatten(), data)
        y = self.wrapper.run(q, tuple(self.kv))
        return F.linear(y.flatten(1), self.local_out), {"kv": flat[:, slots], "context": y}

    def reference(self, x, batch):
        q, k, v = F.linear(x, self.proj).view(batch.n, batch.end, 36, 128).split([32, 2, 2], 2)
        kv = torch.stack([shard(z, self.rank, 2) for z in (k, v)])
        q = q.transpose(1, 2).float()
        k, v = (z.transpose(1, 2).repeat_interleave(16, 1).float() for z in (k, v))
        scores = (q @ k.mT) * 128**-0.5
        mask = torch.ones(batch.end, batch.end, device=DEVICE, dtype=torch.bool).triu(1)
        probs = scores.masked_fill(mask, -torch.inf).softmax(-1)
        y = (probs @ v).transpose(1, 2).to(DTYPE)
        return F.linear(y.reshape(-1, 4096), self.out), {
            "kv": kv, "context": shard(y[:, -batch.t:], self.rank, 2).flatten(0, 1),
        }


class Experts:
    def __init__(self, rank):
        self.gate = noise(128, WIDTH, scale=0.0005)
        self.gate[:, :128] += torch.eye(128, device=DEVICE, dtype=DTYPE) * 0.5
        self.correction = noise(128, scale=0.005).float()
        self.up = noise(128, 1856, WIDTH, scale=WIDTH**-0.5)
        self.down = noise(128, WIDTH, 1856, scale=0.06 / 1856**0.5)
        self.shared_up = noise(3712, WIDTH, scale=WIDTH**-0.5)
        self.shared_down = noise(WIDTH, 3712, scale=0.06 / 3712**0.5)
        self.local_up = shard(self.up, rank, 1)
        self.local_down = shard(self.down, rank, 2)
        self.local_shared_up = shard(self.shared_up, rank)
        self.local_shared_down = shard(self.shared_down, rank, 1)

    @staticmethod
    def mlp(x, up, down):
        return F.linear(F.relu(F.linear(x, up)).square(), down)

    def run(self, x, batch):
        scores = F.linear(x.float(), self.gate.float()).sigmoid()
        ids = (scores + self.correction).topk(6).indices
        weights = F.normalize(scores.gather(1, ids), p=1, dim=1) * 2.5
        routed = fused_experts_impl(
            x, self.local_up, self.local_down, weights, ids.int(),
            activation="relu2", is_gated=False, no_combine=True,
        ).float().sum(1).to(DTYPE)
        shared = self.mlp(x, self.local_shared_up, self.local_shared_down)
        return shared + routed, {"routing": ids.sort(-1).values}

    def reference(self, x, batch):
        scores = (x.float() @ self.gate.float().T).sigmoid()
        ids = (scores + self.correction).argsort(descending=True)[:, :6]
        weights = scores.gather(1, ids)
        weights = 2.5 * weights / weights.sum(1, keepdim=True)
        routed = torch.zeros_like(x, dtype=torch.float32)
        for i in range(128):
            rows, cols = torch.where(ids == i)
            if not rows.numel():
                continue
            values = self.mlp(x[rows], self.up[i], self.down[i])
            routed.index_add_(0, rows, weights[rows, cols, None] * values)
        shared = self.mlp(x, self.shared_up, self.shared_down)
        route = ids.view(batch.n, batch.end, 6)[:, -batch.t:].reshape(-1, 6)
        return shared + routed.to(DTYPE), {"routing": route.sort(-1).values}
