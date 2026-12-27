"""Single-rank DeepSeek-V3 dense MLP on the SGLang v0.5.6.post2 Triton path."""

import torch
from sgl_kernel import silu_and_mul
from sglang.srt.layers.quantization.fp8_kernel import (
    per_token_group_quant_fp8,
    w8a8_block_fp8_matmul_triton,
)

BLOCK = 128
HIDDEN, INTERMEDIATE = 7168, 18432


class BlockFP8:
    """Borrow contiguous E4M3FN [out, in] and FP32 dequantization multipliers.

    The loader supplies finite weights and keeps both buffers immutable.
    """

    def __init__(self, weight: torch.Tensor, weight_scale_inv: torch.Tensor):
        if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn or not weight.is_cuda:
            raise ValueError("expected CUDA E4M3FN weight matrix")
        n, k = weight.shape
        if not n or not k or n % BLOCK or k % BLOCK:
            raise ValueError("expected whole 128x128 weight blocks")
        if (weight_scale_inv.device != weight.device or weight_scale_inv.dtype != torch.float32
                or weight_scale_inv.shape != (n // BLOCK, k // BLOCK)
                or not weight.is_contiguous() or not weight_scale_inv.is_contiguous()):
            raise ValueError("expected contiguous weights and one CUDA FP32 scale per block")
        if not (torch.isfinite(weight_scale_inv) & (weight_scale_inv > 0)).all().item():
            raise ValueError("scales must be finite and positive")
        self.weight, self.scale = weight, weight_scale_inv

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if (x.ndim != 2 or not x.size(0) or x.size(1) != self.weight.size(1)
                or x.dtype != torch.bfloat16 or not x.is_contiguous()
                or x.device != self.weight.device):
            raise ValueError("expected nonempty contiguous BF16 activations on the weight device")
        # The selected Triton kernels use signed 32-bit element offsets.
        if max(x.numel(), self.weight.numel(), x.size(0) * self.weight.size(0)) >= 2**31:
            raise ValueError("FP8 projection exceeds supported indexing range")
        with torch.cuda.device(x.device):
            q, scales = per_token_group_quant_fp8(x, BLOCK, column_major_scales=False)
            return w8a8_block_fp8_matmul_triton(
                q, self.weight, scales, self.scale, [BLOCK, BLOCK], output_dtype=x.dtype
            )


class DenseFP8:
    """The caller owns storage, stream order and the fence before scheduler completion."""

    def __init__(self, gate_up: BlockFP8, down: BlockFP8):
        if (gate_up.weight.shape != (2 * INTERMEDIATE, HIDDEN)
                or down.weight.shape != (HIDDEN, INTERMEDIATE)
                or gate_up.weight.device != down.weight.device):
            raise ValueError("expected TP1 V3 packed gate/up and down on one CUDA device")
        self.gate_up, self.down = gate_up, down

    def stages(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gate_up = self.gate_up(x)
        with torch.cuda.device(gate_up.device):
            activated = silu_and_mul(gate_up)
        return gate_up, activated, self.down(activated)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stages(x)[-1]
