# Synthetic hybrid inference on two GPUs

This is a hardware correctness test for a shortened BF16 Nemotron-H stack.
The public [NVIDIA Nemotron 3 Nano 30B-A3B configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/bf77c3174f68ad409e1c2aa60daeb46e32d1c606/config.json)
and [model implementation](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/bf77c3174f68ad409e1c2aa60daeb46e32d1c606/modeling_nemotron_h.py)
define the shapes and operators. The [Rust TP2 worker](tp_native.md)
uses synthetic weights and two local ranks in one process. It loads
no checkpoint. The public chat demo runs separately.

## Run

Use the [checked Linux host](build.md#local-build), the
[default executor](device.md#python-free-qwen-worker), two visible GPUs
and `libnccl.so.2`. The test uses PyTorch for the CPU reference. Run
from the repository root and check the [TP2 report](tp_native.md#tests).

```sh
.venv/bin/python -B -m tests.tp_parity --binary "$BINARY" --executor "$DEVICE" --output results
```

The equivalent remote probe consumes two L4s on Modal. Use a fresh
output directory. `--mode tp-native` runs the same probe.

```sh
modal run tools/validate.py --binary "$BINARY" --executor "$DEVICE" \
    --mode hybrid --out results/hybrid-trial
```

## What runs

The test manually encodes the five-block `M*EME` slice corresponding to
zero-based layers 4–8. It exercises Mamba → attention, attention → MoE,
MoE → Mamba and Mamba → MoE. Those four boundaries cover part of the
52-layer pattern. The fixture instantiates each block directly with the
dimensions below. Every block has RMS pre-normalization and a residual
connection.

| Component | Whole block | Each TP2 rank |
| --- | --- | --- |
| Hidden and vocabulary | 2,688 and 131,072 | Replicated embedding, 65,536 output logits |
| Mamba2 | 64 heads × 64, 8 B/C groups | 32 heads × 64, 4 groups, input projection 5,152 wide |
| Recurrent state | FP32, state dimension 128 | 32 × 64 × 128 per request |
| Depthwise SiLU convolution | 6,144 channels, width 4 | BF16, 3,072 channels, 3 previous samples |
| Causal GQA | 32 Q heads and 2 KV heads × 128 | 16 Q heads and 1 KV head × 128, NHD order |
| ReLU² routed experts | 128 experts, 1,856 wide, top 6 | All 128 sharded to width 928 |
| Shared expert | 3,712 wide | 1,856 wide |

The Rust executor uses native CUDA kernels, five BF16 all-reduces and
one logits all-gather per complete plan. The checked host issues launch
permits and receives both ranks' completions over the [TP2 wire](tp_native.md#private-loopback-wire).

### Earlier Python fixture

The remaining sections describe the earlier Python implementation with
seed 20261226 and the SGLang 0.5.6.post2 image. The launch traces, GPU
memory and numerical results belong to that implementation. The Rust
worker uses a different deterministic weight generator.

In that fixture the Rattle process runs only on rank zero. It admits one cold request with a
147-token prompt, then two requests sharing the first 128 tokens and diverging
on their 19-token suffixes. Rattle supplies the physical 16-token pages, limits
and tickets. A versioned broadcast distributes each plan. Each rank validates
the requested tokens, start position, monotone tickets and absence of shared
writes. Each of the three requests emits three tokens. The first comes from
prompt processing and the next two from single-token updates.

The Python test retains Mamba state and convolution history at plan boundaries
under the exact pair of token prefix and physical page path. Forks copy the
checkpoint before mutating state. Unavailable checkpoints fail the test.
This policy only covers the fixed trace with ample pages. Eviction, replay,
retraction and crash recovery require separate tests.

The worker uses [SGLang's Mamba2 operators](https://github.com/sgl-project/sglang/tree/v0.5.6.post2/python/sglang/srt/layers/attention/mamba)
for convolution, varlen scan with 128-token chunks, selective updates and
gated group normalization. FlashInfer FA2 paged prefill handles both prompt
and one-token attention, matching this repository's use of the prefill
wrapper. The sigmoid router uses one group, correction bias, renormalization
and scale 2.5. Synthetic embeddings separate the six selected experts from
near ties while varying the selection with token ID. SGLang's [Triton fused
experts](https://github.com/sgl-project/sglang/blob/v0.5.6.post2/python/sglang/srt/layers/moe/fused_moe_triton/fused_moe.py)
compute both routed projections. PyTorch sums the weighted outputs and runs
the shared expert. A BF16 NCCL sum closes each block. The final projection
gathers both vocabulary shards. A barrier precedes scheduler acknowledgement.

## Evidence and limits

Each report records seven plans, layer comparisons, profiler kernel names,
launch counts, grid and thread block dimensions when provided by CUPTI, and
per-rank collective input bytes from the actual tensors. The measured scope
excludes the reference and control broadcasts. JIT tuning may add launches.
For a batch of B rows and T new tokens, each of the five reductions takes
B × T × 2,688 × 2 bytes per rank. The vocabulary gather contributes
B × 65,536 × 2 bytes per rank. These counts describe payloads, excluding
transport overhead. The pinned [selective update kernel](https://github.com/sgl-project/sglang/blob/v0.5.6.post2/python/sglang/srt/layers/attention/mamba/ops/mamba_ssm.py)
uses a four-channel tile for state dimension 128 and four warps. The test
checks grid (16, B, 32) and block (128, 1, 1) when captured. Other launch
dimensions are observations, without a matched full-depth trace.

Each rank recomputes the entire logical history with unsharded weights,
conditioning on the TP worker's token choices. The reference shares the
normalization and expert MLP helpers. This tests cached execution against
recomputation of this slice. Parity with NVIDIA's complete model remains
untested. The reference uses grouped convolution, serial FP32 recurrence,
dense masked attention and individual expert MLPs. It checks the current
scan and attention outputs, full visible KV, recurrent and convolution state,
exact routed expert sets, all five residual updates and all 131,072 tail
logits. Each row must stay within 5% relative L2 for intermediate tensors
and 2.5% for logits. The chosen token must be within 0.1 logit of the
reference maximum. These are regression thresholds for BF16 reduction
order differences. The reports retain exact greedy choices and errors.

The test leaves full-depth execution, long context, ragged or large batches,
separate decode attention kernels, real weights, distributed failures and
performance unmeasured. Its test-only Python worker exercises the checked
scheduler. It adds no formal proof of CUDA kernels, TP progress or cache
safety, and makes no claim about production model support or quality.

## Observed two-L4 run

On 2026-12-27 UTC, both ranks passed all seven plans with PyTorch
2.9.1+cu129 and NCCL 2.27.5. Both ranks matched all ten reference
argmax choices, including the intermediate chunk. Maximum relative L2
was 0.004192 for logits and 0.008223 across all compared tensors.
The leader reported 256 prefix hits in tokens, 11 cached pages and zero
pinned, committed, active or waiting at retirement. Peak allocated PyTorch
memory was 9,741,485,056 bytes on each rank, including reference weights.

Representative tracked launches from rank zero follow. Each entry gives
one observed grid and thread block, and excludes tuning variants.

| CUDA kernel family | 1 × 128 prefill | 2 × 1 decode |
| --- | --- | --- |
| Mamba2 chunk scan / selective update | (32,1,32) / (128,1,1) | (16,2,32) / (128,1,1) |
| Causal convolution / update | (1,3072,1) / (128,1,1) | (2,48,1) / (64,1,1) |
| Fused MoE, first recorded launch | (4901,1,1) / (128,1,1) | (3538,1,1) / (128,1,1) |
| FlashInfer paged attention | (16,1,1) / (32,4,1) | (4,1,1) / (32,1,4) |
| NCCL BF16 ring all-reduce | (2,1,1) / (288,1,1) | (1,1,1) / (512,1,1) |

The corresponding per-rank input sizes were 688,128 and 10,752 bytes per
layer reduction, and 131,072 and 262,144 bytes for the logits all-gather.
Both collective families appeared in the traces. SGLang warned that its
MoE tuning table did not have a matching entry for this L4 case. It used
a default configuration and the trace confirmed actual fused GPU kernels.
There was no full-depth production run to compare dispatch choices.

The original post-run checker rejected missing repeated launches and mismatched
collective sizes. All seven plans on both ranks recorded two convolutions,
two scans or updates, four expert launches, one paged attention kernel,
five reductions and one gather. Removing one reduction, gather, expert
launch or recurrent launch from the second rank failed validation. The
original generic launcher receipt carried the CPU seed count. Both rank
reports identify the actual fixed seed. A later launcher separated them.

## Evidence audit (2026-12-26 PT)

The launch table and seven-plan results above come from
`hybrid1/hybrid-{0,1}.json`. The `hybrid1/inputs.json` hashes for
`tests/hybrid_lab.py` and `tests/hybrid_kernels.py` match `97f77c0`.

The separate `ranks3/ranks-{0,1}.json` receipts use the same fixture sources
with the checked ranks controller. They record five committed plans, two
cancelled plans, fencing on rank disagreement and rejection of a missing
gather output. This run extends the protocol coverage on the same five-block
layout. See the [two-rank controller report](ranks.md#evidence).
