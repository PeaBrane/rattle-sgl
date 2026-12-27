# DeepSeek-V3 paged latent attention

The [worker](../serving/mla.py) exercises one attention layer at the
[original V3 dimensions](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/configs/config_671B.json).
The checked scheduler issues page tables for chunked prefill and decode.
Each 16-token page stores the 512 compressed coordinates and 64 rotary
key coordinates together for every token. The layer rejects writes to
pages shared between rows in a batch. The caller owns pinning, initialized
prefixes and device synchronization.

The [test](../tests/mla.py) supplies synthetic BF16 weights and post-RoPE
inputs for all 128 heads at TP1. It compares both the latent attention
result and 128-dimensional values against a full-history FP32 reference
that expands the keys and values before attention. The worker
[absorbs the nonrotary key projection](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L429-L496)
into each query. The reference pins the scale independently. Each plan
also checks cache contents including untouched slots and records the
[FlashInfer FA2](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.3/flashinfer/mla.py#L202-L302)
launch with CUDA profiling. Missing or unexpected geometry fails the run.

```sh
modal run tools/validate.py --mode mla --binary "$BINARY" --out results/mla
```

On one L4, `splitMLA2` recorded ten `BatchMLAPagedAttentionKernel`
launches with grid (2, 29, 1) and block (32, 4, 2). The largest per-query
relative L2 error was 0.00363 against a 0.025 bound. A continuation
reused 160 tokens including a decode-filled page. Two forks reused 128
each with noncontiguous page tables. The scheduler finished with zero
pins and commitments.

This test feeds back proxy IDs. It covers neither the rest of the
transformer nor real weights, position encoding, long context, tensor
parallelism, offload or split serving. The GPU implementation and
numerical reference sit outside the Rattle proof boundary.
