"""One BF16 DeepSeek-V3 MLA attention layer over scheduler-owned pages."""

import math

import torch
from flashinfer.mla import BatchMLAPagedAttentionWrapper

from serving.driver import Row

HEADS, NOPE, ROPE, LATENT, VALUE = 128, 128, 64, 512, 128
DTYPE = torch.bfloat16
# DeepSeek-V3 inference/model.py, extended-context scale before absorption.
SCALE = (1 + 0.1 * math.log(40)) ** 2 / math.sqrt(NOPE + ROPE)


class PagedMLA:
    """Serial TP1 execution. The caller pins the prefix and fences completion.

    Inputs are post-RoPE queries and packed [normalized latent, rotary key].
    The output stops before the model's final attention output projection.
    """

    def __init__(self, wkv_b: torch.Tensor, num_pages: int, page_size: int):
        if wkv_b.shape != (HEADS * (NOPE + VALUE), LATENT):
            raise ValueError("expected a full V3 KV up-projection")
        if not wkv_b.is_cuda or wkv_b.dtype != DTYPE:
            raise ValueError("expected CUDA BF16 weights")
        if min(num_pages, page_size) <= 0:
            raise ValueError("invalid page geometry")
        self.wk, self.wv = wkv_b.reshape(HEADS, NOPE + VALUE, LATENT).split((NOPE, VALUE), 1)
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
        self.attention.plan(*metadata, HEADS, LATENT, ROPE, width, causal=True,
                            sm_scale=SCALE, q_data_type=DTYPE, kv_data_type=DTYPE)
        return torch.tensor(slots, dtype=torch.long, device=self.cache.device)

    @torch.no_grad()
    def forward(self, rows: list[Row], query: torch.Tensor,
                packed_kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        count = sum(len(row.tokens) for row in rows)
        if not rows or query.shape != (count, HEADS, NOPE + ROPE):
            raise ValueError("bad MLA query shape")
        if packed_kv.shape != (count, LATENT + ROPE):
            raise ValueError("bad packed MLA KV shape")
        if any(t.device != self.cache.device or t.dtype != DTYPE for t in (query, packed_kv)):
            raise ValueError("MLA input device or dtype mismatch")
        slots = self._plan(rows)
        q, q_pe = query.split((NOPE, ROPE), -1)
        absorbed = torch.einsum("thd,hdc->thc", q, self.wk).contiguous()
        self.cache.flatten(0, 1).index_copy_(0, slots, packed_kv)
        ckv, kpe = self.cache.split((LATENT, ROPE), -1)
        latent = self.attention.run(absorbed, q_pe.contiguous(), ckv, kpe)
        values = torch.einsum("thc,hdc->thd", latent, self.wv)
        return latent, values
