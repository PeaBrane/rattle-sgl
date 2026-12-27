"""Five synthetic Qwen3.5-0.8B text blocks. One CUDA rank, equal-length scheduler rows."""

import torch
import torch.nn.functional as F
from flashinfer.norm import rmsnorm
from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
from flashinfer.rope import apply_rope_pos_ids_inplace
from sglang.srt.layers.attention.fla.chunk import chunk_gated_delta_rule
from sglang.srt.layers.attention.fla.fused_gdn_gating import fused_gdn_gating
from sglang.srt.layers.attention.fla.fused_recurrent import fused_recurrent_gated_delta_rule
from sglang.srt.layers.attention.fla.layernorm_gated import rms_norm_gated
from sglang.srt.layers.attention.mamba.causal_conv1d import causal_conv1d_fn, causal_conv1d_update

DT, EPS = torch.bfloat16, 1e-6
WIDTH, FFN, VOCAB = 1024, 3584, 248320
PAGE, PAGES, CHUNK = 16, 40, 128
LINEAR = (0, 1, 2, 4)


def sample(*shape, scale=1., center=0.):
    return torch.randn(*shape, device="cuda", dtype=DT).mul_(scale).add_(center)


def matrix(out, width=WIDTH, scale=1.):
    return sample(out, width, scale=scale * width**-0.5)


class Delta:
    def __init__(self):
        self.qkv, self.z = matrix(6144), matrix(2048)
        self.a, self.b = matrix(16), matrix(16)
        self.conv = sample(6144, 4, scale=.5)
        self.log_a = torch.linspace(-2., -.25, 16, device="cuda")
        self.bias = torch.linspace(-3., -1., 16, device="cuda")
        self.gamma = sample(128, center=1., scale=.05)
        self.out = matrix(WIDTH, 2048, .1)

    def run(self, x, batch, count, previous):
        idx = torch.arange(batch, device="cuda", dtype=torch.int32)
        starts = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * count
        initial = None
        if previous:
            # Copy before the in-place convolution. Two rows may share the same snapshot.
            conv, initial = (torch.stack(parts) for parts in zip(*previous, strict=True))
        else:
            conv = x.new_zeros((batch, 6144, 3))
        raw = F.linear(x, self.qkv)
        if count == 1:
            mixed = causal_conv1d_update(raw, conv, self.conv, activation="silu", conv_state_indices=idx)
            rule = fused_recurrent_gated_delta_rule
        else:
            mixed = causal_conv1d_fn(
                raw.T, self.conv, query_start_loc=starts, cache_indices=idx, conv_states=conv,
                has_initial_state=torch.full((batch,), bool(previous), device="cuda"), activation="silu",
            ).T
            rule = chunk_gated_delta_rule
        q, k, v = (z.reshape(1, -1, 16, 128).contiguous() for z in mixed.chunk(3, -1))
        g, beta = fused_gdn_gating(self.log_a, F.linear(x, self.a), F.linear(x, self.b), self.bias)
        y, state = rule(q, k, v, g, beta, initial_state=initial, output_final_state=True,
                        cu_seqlens=starts, use_qk_l2norm_in_kernel=True)
        if state.shape != (batch, 16, 128, 128) or state.dtype != torch.float32:
            raise AssertionError("unexpected Gated DeltaNet state")
        gated = rms_norm_gated(x=y.reshape(-1, 128), weight=self.gamma, bias=None,
                               z=F.linear(x, self.z).view(-1, 128), eps=EPS,
                               norm_before_gate=True, is_rms_norm=True)
        return F.linear(gated.view(-1, 2048), self.out), {
            "conv": conv, "state": state, "delta": y.view(batch, count, 16, 128),
            "gated": gated.view(batch, count, 2048),
        }


class Full:
    def __init__(self):
        self.query_gate, self.key, self.value = matrix(4096), matrix(512), matrix(512)
        self.q_gain, self.k_gain = (sample(256, center=1., scale=.05) for _ in range(2))
        self.out = matrix(WIDTH, 2048, .1)
        self.kv = torch.full((2, PAGES, PAGE, 2, 256), torch.nan, dtype=DT, device="cuda")
        self.attention = BatchPrefillWithPagedKVCacheWrapper(
            torch.empty(128 << 20, device="cuda", dtype=torch.uint8), backend="fa2"
        )

    def run(self, x, rows):
        batch, start, count = len(rows), rows[0].start, len(rows[0].tokens)
        end = start + count
        tables = torch.tensor([r.pages for r in rows], dtype=torch.int32)
        steps = torch.arange(batch + 1, dtype=torch.int32)
        self.attention.plan(
            steps * count, steps * tables.size(1), tables.flatten(),
            torch.full((batch,), (end - 1) % PAGE + 1, dtype=torch.int32),
            8, 2, 256, PAGE, causal=True, q_data_type=DT, kv_data_type=DT,
        )
        slots = (tables.long()[:, :, None] * PAGE + torch.arange(PAGE)).flatten(1)[:, :end].cuda()
        pos = torch.arange(start, end, dtype=torch.int32, device="cuda").repeat(batch)
        q, gate = F.linear(x, self.query_gate).view(-1, 8, 512).chunk(2, -1)
        q = rmsnorm(q.contiguous(), self.q_gain, EPS)
        k = rmsnorm(F.linear(x, self.key).view(-1, 2, 256), self.k_gain, EPS)
        v = F.linear(x, self.value).view(-1, 2, 256)
        apply_rope_pos_ids_inplace(q, k, pos, rotary_dim=64, interleave=False, rope_theta=1e7)
        flat = self.kv.flatten(1, 2)
        for cache, value in zip(flat, (k, v), strict=True):
            cache.index_copy_(0, slots[:, start:].flatten(), value)
        y = self.attention.run(q, tuple(self.kv))
        hidden = (y * gate.sigmoid()).flatten(1)
        return F.linear(hidden, self.out), {
            "key": flat[0, slots], "value": flat[1, slots], "context": y.view(batch, count, 8, 256),
        }


class Slice:
    def __init__(self):
        self.embedding = sample(VOCAB, WIDTH, scale=.5)
        self.layers = [Delta() if i in LINEAR else Full() for i in range(5)]
        self.ffn = [(matrix(2 * FFN), matrix(WIDTH, FFN, .1)) for _ in self.layers]
        self.gain = torch.ones(WIDTH, device="cuda", dtype=DT)

    def run(self, rows, checkpoints):
        batch, count = len(rows), len(rows[0].tokens)
        x = self.embedding[torch.tensor([r.tokens for r in rows], device="cuda")].flatten(0, 1)
        values = {}
        for i, layer in enumerate(self.layers):
            y = rmsnorm(x, self.gain, EPS)
            if i in LINEAR:
                update, data = layer.run(y, batch, count, [ckpt[i] for ckpt in checkpoints])
            else:
                update, data = layer.run(y, rows)
            values.update({f"{i}.{name}": value for name, value in data.items()})
            x = x + update
            up, down = self.ffn[i]
            gate, val = F.linear(rmsnorm(x, self.gain, EPS), up).chunk(2, -1)
            x = x + F.linear(F.silu(gate) * val, down)
        tail = rmsnorm(x.view(batch, count, WIDTH)[:, -1].contiguous(), self.gain, EPS)
        values["logits"] = F.linear(tail, self.embedding)
        return values
