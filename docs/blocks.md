# GPU architecture tests

These probes exercise individual layers with synthetic tensors. The
[Rust executor](../native/executor/src/forward/) runs the model operations.
Python supplies test inputs and independent numerical references. Rattle
checks local decisions on tickets and ownership. Model configuration,
CUDA execution and the binding between device data and tickets remain
trusted. The probes cover selected shapes and workloads only. Full
checkpoint loading, chat quality, throughput and full-model memory use
require separate evidence.

See [TP2](tp_native.md) for the synthetic [hybrid slice](hybrid-lab.md)
and [Qwen3-0.6B](device.md#qwen3-06b-on-linux) for real checkpoint support.

## Run the probes

Use the [checked Linux binaries](build.md#local-build) alongside their
matching verdicts. Keep the build's `inputs.sha256` and
`<controller>.inputs.sha256` files beside the executables so the validator
can reject stale builds before requesting GPUs. Set `BINARY` to the scheduler, `RANKS`, `DELTA` and
`DSA` to the matching controllers and `DEVICE` to the
[Linux release executor](device.md#qwen3-06b-on-linux).
The following Modal commands consume one L4 each, except MoE and EP,
which require two. Choose a new output directory for each run.

```sh
modal run tools/validate.py --mode mla-projected --binary "$BINARY" --executor "$DEVICE" --out results/proj
modal run tools/validate.py --mode gqa --binary "$BINARY" --executor "$DEVICE" --out results/gqa
modal run tools/validate.py --mode fp8 --binary "$BINARY" --executor "$DEVICE" --out results/fp8
modal run tools/validate.py --mode moe --binary "$BINARY" --executor "$DEVICE" --controller "$RANKS" --out results/moe
modal run tools/validate.py --mode ep --binary "$BINARY" --executor "$DEVICE" --controller "$RANKS" --out results/ep
modal run tools/validate.py --mode mla-tier --binary "$BINARY" --executor "$DEVICE" --out results/mla-tier
modal run tools/validate.py --mode delta --binary "$BINARY" --executor "$DEVICE" --controller "$DELTA" --out results/delta
modal run tools/validate.py --mode dsa --binary "$BINARY" --executor "$DEVICE" --controller "$DSA" --out results/dsa
```

Keep `inputs.json`, `receipt.json` and the test reports together.
All named L4 runs and kernel traces below are **historical**. They used
the earlier Python model fixtures. Their launch counts, kernel families,
numerical errors and completion records do not validate the Rust probes.

## Projected MLA

| Attention preset | Hidden / heads / Q rank | Non-rotary QK / V | RoPE theta | YaRN factor and beta fast / slow | Max positions |
|---|---|---|---|---|---|
| [DeepSeek V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json) and [R1](https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad/config.json) | 7168 / 128 / 1536 | 128 / 128 | 10000 | 40, 32 / 1 | 163840 |
| [Original Kimi K2 Instruct](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/22bf139598edbbbcd9226c6ea392200d4b53f4b6/config.json) | 7168 / 64 / 1536 | 128 / 128 | 50000 | 32, 1 / 1 | 131072 |
| [GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash/blob/75fce703a93da3705c4cf8d3caadbac1d1072c78/config.json) | 2048 / 20 / 768 | 192 / 256 | 1000000 | None | 202752 |

The [projection test](../tests/mla_projected.py) uses the executor's
`--probe packed` path and extends the
[paged MLA test](mla.md). Each token carries 512 latent coordinates and
64 rotary coordinates in adjacent complex pairs. DeepSeek and Kimi use
the 4096-position YaRN convention with both magnitude coefficients set to
one. GLM follows [SGLang's projection norms](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/models/deepseek_v2.py#L2516-L2627)
with epsilon 1e−5. The [Transformers 5.2.0 implementation](https://github.com/huggingface/transformers/blob/v5.2.0/src/transformers/models/glm4_moe_lite/modeling_glm4_moe_lite.py#L229-L239)
uses a different default for those two norms.

The earlier FP32 oracle reconstructed unabsorbed attention and checked
rotation separately at positions 0, 4095,
4096, 4097 and the final supported position. Long-context attention is
untested. In `splitBlocks1`, each preset ran ten FA2 plans and reused 416
tokens including a decode-filled page and two forks. Worst output relative
L2 was 0.00483, 0.00459 and 0.00399 respectively, rounded up. The limit
was 0.025. The original MLA and projected MLA commands passed individually.
The combined job failed in a separate GQA trace.

### Moving packed MLA pages

The [copy test](../tests/mla_copy.py) uses the V3 profile and packs one
layer's 512 latent and 64 rotary coordinates into a single BF16 plane.
One 16-token page occupies 18,432 bytes. Both halves share the operation
ticket, stream completion and page lifetime. Both pools must use the same
projection weights, rotary convention and logical model.

Use the local two-GPU command for the split copy test. It needs PyTorch
and safetensors for the test harness, plus an executor built with
`--features nixl` and the [NIXL runtime](../native/transfer/README.md)
with CUDA-aware UCX. The default Modal image lacks that setup.

```sh
mkdir -p results
.venv/bin/python -B -m tests.mla_copy --binary "$BINARY" --worker "$DEVICE" \
    --mode split --out results/mla-split.json
```

On L4, `copyTier3` spilled 22 pages and restored 19 after clearing GPU
residency. On two L4s, `copySplit3` transferred a page completed on the
decode GPU back to prefill. Each run exercised a cold prompt, a physical
overwrite, an append and a warm prompt. Both recovered 160 tokens on the
append and 144 on the warm prompt, checked each reused component exactly
and compared outputs with dense cold recomputation. All four streams
produced eight proxy IDs and drained their pins. Requests were sequential.
The kernel launch sample is from warmup only.

## Gated DeltaNet and full attention

The [Qwen3.5-0.8B text configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json)
supplies the dimensions for [five seeded layers](../tests/delta.py).
The `--probe linear` path uses the same sequential update rule for
prefill and decode. The test exercises per-ticket snapshots and guarded
reuse on append and fork.
Three gated delta layers lead into full attention and another delta layer.
The test keeps 16 linear heads of width 128, a 6,144-channel convolution,
FP32 recurrent matrices, gated 8Q/2KV attention of width 256 with 64 rotary
channels, hidden width 1,024 and a 248,320-entry tied projection.

On one L4, `deltaKernel4` executed ten forwards including 128+30 chunking,
decode, append at 160 and two forks at 128. The [test](../tests/delta.py)
checked the chunked and recurrent SGLang kernels, convolution, gating
and paged FA2 launches. All 13 greedy choices matched the cold reference.
Maximum row relative L2 was 0.00636 for logits and 0.00997 for recurrent
state, rounded up. The synthetic tied weights favor copying the last ID.

The [checked selector](../protocols/delta/src/joint.rt) returns the deepest
paired checkpoint within the contiguous KV walk supplied by its caller.
The [test adapter](../tests/delta_guard.py) offered one candidate at a time.
It rejected the convolution from ticket 4 paired with state from ticket 1,
then accepted the matching pair. The scheduler recorded 416 reused tokens.
The adapter retains immutable captures without eviction. It trusts tensor
identity and synchronization and handles partial pages within the same
request. This leaves multi-rank recovery, evictions, and general serving of
the full checkpoint untested.

## Sparse attention index selection

The `--probe packed` indexer exercises the
[DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/config.json),
[GLM-5](https://huggingface.co/zai-org/GLM-5/blob/c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2/config.json)
and [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2/blob/cf457fa734ab149ffef225f80893eb38c6ff5cdc/config.json)
widths. The [test](../tests/dsa.py) runs one layer-2 producer per profile
on a noncontiguous cache with 64-token pages. Each run has 2,177 prefill
queries, one cached decode and a 129-query fork at 2,176 tokens.

On one L4, `dsaKernel4` compared all 6,921 rows against a full CPU sort
of the computed scores. Every selected value matched, with unique causal
indices. The largest absolute difference against FP64 scoring of the same
rounded inputs was below 0.00000102. There were no cutoff inversions or ties
in the sparse rows. For the final query of each plan, the [Rattle guard](../protocols/dsa/src/dsa.rt)
resolved 2,048 choices, covering 18,432 slot checks. GLM-5.2 allowed
layers 3–5 to reuse the layer-2 selection and rejected layer 6. The other
two profiles rejected layer 3.

That run used a PyTorch CUDA reference for index selection. The DeepSeek
case stored E4M3 codes with separate scales and computed scores in FP32
after dequantization. The trace covers those reference launches. Production sparse
kernels, value aggregation, packed FP8 storage, other layers and distributed
execution are outside the test. The driver supplies synthetic page lifetimes.
The proof checks eligibility and slot resolution on supplied metadata.
It does not prove numerical top-k or atomicity with a subsequent GPU read.

## Grouped-query attention

| Config | Hidden | Q / KV heads | RMSNorm axes | RoPE prefix / base | Bias |
| --- | ---: | ---: | --- | --- | --- |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json) | 2048 | 32 / 4 | per head | 128 / 1M | none |
| [Qwen3-235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/8efa61729e24bd65b1d152b5ab5409052aa80e65/config.json) | 4096 | 64 / 4 | per head | 128 / 1M | none |
| [MiniMax-M2.5](https://huggingface.co/MiniMaxAI/MiniMax-M2.5/blob/36f171c15db66576b4b40a4011eb77fe9ac770c2/config.json) | 3072 | 48 / 8 | Q width 6144 and K width 1024 separately | 64 / 5M | none |
| [GLM-4.7](https://huggingface.co/zai-org/GLM-4.7/blob/602d01efcdd332c5238ca4bcede555defbe83eb7/config.json) | 5120 | 96 / 8 | per head | 64 / 1M | QKV only |

The `--probe linear` path uses BF16 projections throughout,
including MiniMax where the checkpoint uses FP8. Heads are 128 wide.
[MiniMax](https://huggingface.co/MiniMaxAI/MiniMax-M2.5/blob/36f171c15db66576b4b40a4011eb77fe9ac770c2/modeling_minimax_m2.py#L191-L289)
normalizes the entire Q and K projections separately. A future sharded
implementation must combine the squared norms across ranks.
The [test](../tests/gqa.py) compares the cached values, keys, attention
and output to dense FP32 recomputation. The older fixture compared the FA2 grid and
block to the [selected FlashInfer plan](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.3/include/flashinfer/attention/prefill.cuh#L2391-L2410).

The first two per-forward captures missed required launches in the second
trace. Both failures remain excluded from launch evidence. The single
capture in `splitGqa3` passed all 40 forwards with 80 GPU markers. Each
interval required both normalizations, RoPE and the planned FA2 kernel.
The final run, `splitGqa4`, repeated all 40 passes with an independent
config extract and a low-variance probe for the normalization epsilon.
Worst output relative L2 was 0.00655 against a 0.025 limit. Each model
reused 416 tokens and drained all pins and commitments. No timings use
these markers.

## Tensor-parallel feed-forward layers

| Case and pinned dimensions | Hidden | Experts × width, top k | Split width per rank | Extra branch |
| --- | ---: | ---: | ---: | --- |
| [nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/bf77c3174f68ad409e1c2aa60daeb46e32d1c606/config.json) | 2688 | 128 × 1856, 6 | 928 | Shared 3712 |
| [qwen3](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json) | 2048 | 128 × 768, 8 | 384 | None |
| [qwen3_next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json) | 2048 | 512 × 512, 10 | 256 | Sigmoid-gated shared 512 |
| [v3_dense_bf16](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json) | 7168 | Dense 18432 | 9216 | One initial dense FFN |
| v3_moe_bf16 | 7168 | 256 × 2048, 8 | 1024 | Shared 2048 |
| policy_probe | 2048 | 128 × 768, 8 | 384 | Artificial grouped softmax without renormalization |

The [MoE test](../tests/moe_lab.py) runs `--probe experts` in one executor
process with two local CUDA devices and NCCL. Each rank holds half of
every expert's inner width.
The router supports softmax or sigmoid scores and optional group pruning.
Correction affects eligibility only. The test compares the results with
unsharded FP32 recomputation. The original routing checks included a
group that needed the correction to qualify and a case where maximum
and top-two sum selected different groups. The reference used FP64 logits
and sorting to verify routing.

In `splitMoe2`, each rank recorded 36 plans, six cancelled after enqueue,
60 fused expert kernels and 36 NCCL sums. Both rank reports agreed on
plans, rows, collective sizes and publications. Each case reused 256
tokens and drained its reservations. Worst committed row relative L2 was
0.00709 against a 0.04 limit. The traces do not establish dense or shared
GEMM identity. Some shapes used default tuning. V3 here uses BF16.

## Expert-parallel dispatch and combine

In EP mode each L4 holds 64 whole Nemotron-shaped experts. A route
assigns six experts per token. [The checked controller](../protocols/ranks/src/protocol.rt)
requires both ranks to acknowledge one two-by-two matrix of assignment
counts. It derives send and receive splits by rank, reverses them for
combine and requires a quiescence report for completion. A delayed
message from a different plan cannot advance this one. The original TP
mode keeps its own protocol. Run [the CPU replay](../protocols/ranks/replay_ep.py)
against the same controller with one binary path argument.

The `--probe experts` path uses NCCL across two local devices for
activation exchange. Counts alone cannot establish correct packing.
The [test](../tests/ep_lab.py) checks row identities and compares per-slot
and combined values to unsharded FP32 computation. In `splitEp1`,
[both rank receipts](../tests/ep_check.py) passed ten paired plans,
including asymmetric traffic, one idle peer and cancellation during
dispatch, between exchanges and during combine. Three plans aborted.
Worst relative L2 was 0.00545 against a 0.04 limit. Two forks reused
256 logical tokens. No attention layer ran in this test.

Buffer capacity, ordering within splits, agreement on model and routed
assignments, and truthful synchronization remain adapter obligations.
Progress needs healthy ranks, eventual delivery, fair dispatch and
terminating GPU work and collectives. A timeout cannot release a page.

## Blockwise FP8

The `--probe fp8` path runs the dense V3 MLP at TP1 on SM89 or newer
using NVRTC, FP8 matrix instructions and BF16 inputs and outputs.
It packs gate and up into 36,864 × 7,168 and projects down with
7,168 × 18,432. Each E4M3FN block of 128 × 128 has one positive FP32
dequantization multiplier. Activations use 128-value groups per row.
The [reference](../tests/fp8.py) keeps independent copies of the supplied
weights and scales and expands them before the FP32 GEMMs.

In the earlier Triton implementation on L4, `splitFP8B` covered 128 and 15 prefill rows and one decode row.
All six [Triton GEMMs](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/layers/quantization/fp8_kernel.py#L745-L766)
and six activation quantizers matched the expected launch geometry.
The six compiled specializations contained E4M3 × E4M3 MMA with FP32
accumulation in their PTX. Worst end-to-end row relative L2 was 0.02673
against a 0.045 bound. This excludes FP8 routed experts, partial blocks,
checkpoint loading and physical KV storage.
