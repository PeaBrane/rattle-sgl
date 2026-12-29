"""Single-GPU Qwen3-0.6B inference over scheduler-owned physical pages."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
import torch.nn.functional as F
from flashinfer.activation import silu_and_mul
from flashinfer.norm import fused_add_rmsnorm, rmsnorm
from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
from flashinfer.rope import apply_rope_pos_ids_inplace
from safetensors.torch import load_file


class Row(Protocol):
    rid: int
    start: int
    tokens: list[int]
    pages: list[int]
    ticket: int


@dataclass
class _Layer:
    input_norm: torch.Tensor
    qkv: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    out: torch.Tensor
    post_norm: torch.Tensor
    gate_up: torch.Tensor
    down: torch.Tensor
    cache: tuple[torch.Tensor, torch.Tensor]


@dataclass
class _Decode:
    attention: BatchPrefillWithPagedKVCacheWrapper
    inputs: torch.Tensor
    graph: torch.cuda.CUDAGraph | None = None
    logits: torch.Tensor | None = None


@dataclass
class _PlanBank:
    prefill: BatchPrefillWithPagedKVCacheWrapper
    decode: dict[int, _Decode]
    packed: torch.Tensor
    lengths: torch.Tensor
    device_indices: torch.Tensor
    predictions: torch.Tensor


def _layer(weights, index, cache_shape):
    def w(name):
        return weights.pop(f"model.layers.{index}.{name}.weight")

    key, value = torch.empty((2, *cache_shape), device="cuda", dtype=torch.bfloat16)
    return _Layer(
        w("input_layernorm"),
        torch.cat([w(f"self_attn.{name}_proj") for name in ("q", "k", "v")]),
        w("self_attn.q_norm"),
        w("self_attn.k_norm"),
        w("self_attn.o_proj"),
        w("post_attention_layernorm"),
        torch.cat([w("mlp.gate_proj"), w("mlp.up_proj")]),
        w("mlp.down_proj"),
        (key, value),
    )


class Qwen:
    """Serial executor. The caller supplies every live prefix and owns its lifetime."""

    def __init__(self, model_dir: str, num_pages: int, page_size: int):
        if num_pages <= 0 or page_size <= 0:
            raise ValueError("invalid KV cache dimensions")
        config = json.loads((Path(model_dir) / "config.json").read_text())
        expected = {
            "model_type": "qwen3",
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "hidden_size": 1024,
            "hidden_act": "silu",
            "attention_bias": False,
            "tie_word_embeddings": True,
            "rope_scaling": None,
            "sliding_window": None,
        }
        for key, value in expected.items():
            if config.get(key) != value:
                raise ValueError(f"unsupported Qwen3-0.6B config field {key}")
        self.eps = config["rms_norm_eps"]
        self.theta = float(config["rope_theta"])
        self.max_context = config["max_position_embeddings"]
        self.num_pages = num_pages
        self.page_size = page_size

        weights = load_file(
            str(Path(model_dir) / "model.safetensors"), device=f"cuda:{torch.cuda.current_device()}"
        )
        if any(t.dtype != torch.bfloat16 for t in weights.values()):
            raise ValueError("expected BF16 Qwen3-0.6B weights")
        self.embedding = weights.pop("model.embed_tokens.weight")
        self.final_norm = weights.pop("model.norm.weight")
        cache_shape = (num_pages, page_size, 8, 128)
        self.layers = [_layer(weights, i, cache_shape) for i in range(28)]
        self.workspace = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")
        self.prefill = BatchPrefillWithPagedKVCacheWrapper(self.workspace, backend="fa2")
        self.decode: dict[int, _Decode] = {}
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.last_logits: torch.Tensor | None = None

    @torch.inference_mode()
    def prepare_pipeline(self, max_rows: int) -> str:
        """Two banks, leased by Rust until each stream event completes."""
        rows = min(max_rows, self.num_pages)
        pages_per_row = min(self.num_pages, (self.max_context + self.page_size - 1) // self.page_size)
        # Writes are exclusive, prefix reads may repeat. Three input vectors,
        # two indptrs, page indices, last-page lengths and one tail per row.
        tokens = min(rows * self.max_context, self.num_pages * self.page_size)
        indices = rows * pages_per_row
        words = 3 * tokens + indices + 4 * rows + 2

        def bank(prefill, decode):
            return _PlanBank(
                prefill, decode,
                torch.empty(words, dtype=torch.int32, device="cpu", pin_memory=True),
                torch.empty(rows, dtype=torch.int32, device="cpu", pin_memory=True),
                torch.empty(indices, dtype=torch.int32, device=self.stream.device),
                torch.empty(rows, dtype=torch.int64, device="cpu", pin_memory=True),
            )

        # The stream orders all device accesses, including the shared float
        # workspace. plan() can rewrite host staging before that stream catches up.
        with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream):
            second = BatchPrefillWithPagedKVCacheWrapper(self.workspace, backend="fa2")
            self._pipeline = (bank(self.prefill, self.decode), bank(second, {}))
        return "qwen-pipeline-v1"

    def _decode(self, size: int, cache: dict[int, _Decode]) -> _Decode | None:
        if size in cache:
            return cache[size]
        # Bound graph memory. Larger or uncommon batches still use paged attention.
        if size > 128 or len(cache) >= 12:
            return None

        def buffer(n):
            return torch.empty(n, dtype=torch.int32, device="cuda")

        # Shared prefixes can put the same physical page in several page tables.
        per_row = (self.max_context + self.page_size - 1) // self.page_size
        attention = BatchPrefillWithPagedKVCacheWrapper(
            self.workspace,
            backend="fa2",
            use_cuda_graph=True,
            qo_indptr_buf=buffer(size + 1),
            paged_kv_indptr_buf=buffer(size + 1),
            paged_kv_indices_buf=buffer(size * min(per_row, self.num_pages)),
            paged_kv_last_page_len_buf=buffer(size),
        )
        cache[size] = _Decode(attention, buffer((3, size)))
        return cache[size]

    def _pack(self, rows):
        tokens, positions, slots = [], [], []
        qo, kv, indices, last = [0], [0], [], []
        used, written = set(), set()
        page_size = self.page_size
        for row in rows:
            end = row.start + len(row.tokens)
            if not row.tokens or row.start < 0 or end > self.max_context:
                raise ValueError(f"invalid token span for request {row.rid}")
            count = (end + page_size - 1) // page_size
            pages = row.pages[:count]
            if len(pages) != count or min(pages) < 0 or max(pages) >= self.num_pages:
                raise ValueError(f"invalid page table for request {row.rid}")
            writes = pages[row.start // page_size :]
            if (
                len(set(pages)) != count
                or not written.isdisjoint(pages)
                or not used.isdisjoint(writes)
            ):
                raise ValueError(f"aliased writable page for request {row.rid}")
            used.update(pages)
            written.update(writes)
            indices.extend(pages)
            kv.append(len(indices))
            last.append((end - 1) % page_size + 1)
            tokens.extend(row.tokens)
            qo.append(len(tokens))
            positions.extend(range(row.start, end))
            slots.extend(
                pages[p // page_size] * page_size + p % page_size
                for p in range(row.start, end)
            )
        if min(tokens) < 0 or max(tokens) >= len(self.embedding):
            raise ValueError("token outside Qwen vocabulary")

        inputs = torch.tensor([tokens, positions, slots], dtype=torch.int32, device="cpu")
        plan = [torch.tensor(x, dtype=torch.int32, device="cpu") for x in (qo, kv, indices, last)]
        return inputs, plan

    def _run(self, attention, inputs, tails=None):
        tokens, positions, slots = inputs.unbind()
        slots = slots.long()
        residual = F.embedding(tokens, self.embedding)
        hidden = rmsnorm(residual, self.layers[0].input_norm, self.eps)
        for i, layer in enumerate(self.layers):
            if i:
                fused_add_rmsnorm(hidden, residual, layer.input_norm, self.eps)
            qkv = F.linear(hidden, layer.qkv).view(-1, 32, 128)
            q, k, v = qkv.split((16, 8, 8), dim=1)
            q = rmsnorm(q, layer.q_norm, self.eps)
            k = rmsnorm(k, layer.k_norm, self.eps)
            apply_rope_pos_ids_inplace(q, k, positions, rope_theta=self.theta)
            key, value = layer.cache
            key.flatten(0, 1).index_copy_(0, slots, k)
            value.flatten(0, 1).index_copy_(0, slots, v)
            context = attention.run(q, layer.cache)
            hidden = F.linear(context.flatten(1), layer.out)
            fused_add_rmsnorm(hidden, residual, layer.post_norm, self.eps)
            hidden = F.linear(silu_and_mul(F.linear(hidden, layer.gate_up)), layer.down)
        fused_add_rmsnorm(hidden, residual, self.final_norm, self.eps)
        if tails is not None:
            hidden = hidden.index_select(0, tails)
        return F.linear(hidden, self.embedding)

    def _run_decode(self, decode, inputs):
        decode.inputs.copy_(inputs, non_blocking=True)
        # Warm up once on the capture stream. Only the plan and inputs
        # change on replay, including when a request crosses a page.
        if decode.logits is None:
            decode.logits = self._run(decode.attention, decode.inputs)
            return decode.logits
        if decode.graph is None:
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            try:
                decode.logits = self._run(decode.attention, decode.inputs)
            finally:
                graph.capture_end()
            decode.graph = graph
        decode.graph.replay()
        return decode.logits

    def _logits(self, inputs, plan, tails=None, bank=None, graph_bucket=None):
        size = plan[3].numel()
        single = inputs.shape[1] == size
        prefill, cache = (self.prefill, self.decode) if bank is None else (bank.prefill, bank.decode)
        if graph_bucket is None:
            decode = self._decode(size, cache) if single else None
        else:
            # Never enter capture or silently fall back with work in flight.
            if graph_bucket != (size if single else 0):
                raise ValueError("invalid pipeline graph bucket")
            decode = cache.get(graph_bucket) if single else None
            if single and (decode is None or decode.graph is None):
                raise ValueError("pipeline graph not warmed")
        attention = decode.attention if decode else prefill
        lengths = None
        if bank is not None:
            # Compute returns one tail per row. Keep the planner's lengths
            # and indptrs on the host, including during graph replay.
            lengths = bank.lengths[:size]
            torch.index_select(inputs[1], 0, tails, out=lengths)
            lengths.add_(1)
            if decode is not None:
                # FlashInfer 0.5.3 prefill.py:1685 forces a blocking graph
                # copy for CPU page indices, even from a pinned allocation.
                qo, kv, indices, last = plan
                device = bank.device_indices[:indices.numel()]
                device.copy_(indices, non_blocking=True)
                plan = qo, kv, device, last
        attention.plan(
            *plan, 16, 8, 128, self.page_size,
            causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
            seq_lens=lengths,
        )
        if decode is not None:
            return self._run_decode(decode, inputs)
        if not single and tails is None:
            tails = plan[0][1:] - 1
        selected = None if single else tails.cuda(non_blocking=True)
        return self._run(attention, inputs.cuda(non_blocking=True), selected)

    @torch.inference_mode()
    def forward(self, rows: list[Row]) -> list[int]:
        """Reference path for model tests and comparisons."""
        if not rows:
            self.last_logits = None
            return []
        inputs, plan = self._pack(rows)
        with torch.cuda.stream(self.stream):
            self.last_logits = self._logits(inputs, plan)
            return self.last_logits.argmax(dim=-1).tolist()

    @torch.inference_mode()
    def launch(self, packed: bytearray, sizes: list[int], bank=None, graph_bucket=None) -> torch.Tensor:
        """Submit an already validated batch. Rust fences this stream before reading."""
        data = torch.frombuffer(packed, dtype=torch.int32)
        buffers = self._pipeline[bank] if bank is not None else None
        if buffers is not None:
            data = buffers.packed[:data.numel()].copy_(data)
        inputs, qo, kv, indices, last, tails = data.split(sizes)
        with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream):
            logits = self._logits(inputs.view(3, -1), (qo, kv, indices, last), tails, buffers, graph_bucket)
            if buffers is None:
                result = torch.empty(tails.numel(), dtype=torch.int64, pin_memory=True)
            else:
                result = buffers.predictions[:tails.numel()]
            return result.copy_(logits.argmax(dim=-1), non_blocking=True)


def open_device(path: str, device: int, pages: int, width: int):
    """The worker retains this model and its fixed allocations for its lifetime."""
    with torch.cuda.device(device), torch.inference_mode():
        model = Qwen(path, pages, width)
        planes = []
        for layer in model.layers:
            for tensor in layer.cache:
                if (tensor.device != model.stream.device or tensor.shape[:2] != (pages, width)
                        or not tensor.is_contiguous() or tensor.dtype != torch.bfloat16):
                    raise ValueError("incompatible Qwen KV plane")
                planes.append((tensor.data_ptr(), tensor.nbytes))
        return model, model.stream.cuda_stream, model.max_context, len(model.embedding), planes
