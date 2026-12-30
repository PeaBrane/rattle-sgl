# DeepSeek-V3 paged latent attention

The [MLA probe](../tests/mla.py) drives the [Rust executor](device.md#python-free-qwen-worker)
with `--probe packed`. It exercises one synthetic BF16 attention layer
at the [original V3 dimensions](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/configs/config_671B.json)
with 128 heads at TP1. Each 16-token page holds 512 compressed and 64
rotary key coordinates per token. See [projected MLA](blocks.md#projected-mla)
for projection shapes, position encoding and [copy probes](blocks.md#moving-packed-mla-pages).

Use the default Linux release executor and the checked scheduler. The
test harness uses PyTorch and safetensors. The executor uses cuBLAS and
NVRTC. The following remote command consumes one L4.

```sh
modal run tools/validate.py --mode mla --binary "$BINARY" --executor "$DEVICE" --out results/mla
```

## Earlier FlashInfer validation

The retired Python fixture supplied post-RoPE inputs and checked the
latent result and 128-dimensional values against full-history FP32
recomputation. The worker [absorbed the nonrotary key projection](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L429-L496)
into each query. The reference pinned the scale independently and
expanded the keys and values before attention. Each plan checked cache
contents including untouched slots and recorded the [FlashInfer FA2](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.3/flashinfer/mla.py#L202-L302)
launch with CUDA profiling. These launch records apply only to that fixture.

On one L4, `splitMLA2` recorded ten `BatchMLAPagedAttentionKernel`
launches with grid (2, 29, 1) and block (32, 4, 2). The largest per-query
relative L2 error was 0.00363 against a 0.025 bound. A continuation
reused 160 tokens including a decode-filled page. Two forks reused 128
each with noncontiguous page tables. The scheduler finished with zero
pins and commitments.

That test fed back proxy IDs. It covered neither the rest of the
transformer nor real weights, position encoding, long context, tensor
parallelism, offload or split serving. The GPU implementation and
numerical reference sit outside the Rattle proof boundary.
