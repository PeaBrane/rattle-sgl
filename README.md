# rattle-sgl

[Try the live chat](https://huggingface.co/spaces/PeaBrane/rattle-sgl) ·
[Deployment and validation](demo/README.md) ·
[Synthetic TP2 hybrid test](docs/hybrid-lab.md)

An experimental online inference server for Qwen3-0.6B. A Rattle
process owns the request queue, page tables, admission, cancellation and
step planning. An asyncio HTTP front end dispatches a batch at a time to
a BF16 PyTorch worker using paged FlashInfer attention and decode CUDA graphs.
The default mode continuously batches requests on one GPU.

| Serving path | What it exercises |
| --- | --- |
| [Dynamo](docs/dynamo.md) | Stock Dynamo frontend, a custom token adapter and [ZeroMQ KV events](docs/kv-events.md) |
| [Mini-Dynamo](docs/routing.md) | An independent Rattle index at each frontend, queue pressure and tier-aware routing |
| [Chat Completions](docs/chat.md) | Greedy Qwen tool calls with an [OpenAI Agents SDK client](docs/agents.md) |
| [Single-request workers](docs/http.md#optional-workers) | [Two-GPU prefill and decode](docs/disagg.md), [host offload](docs/hicache.md) or [greedy speculation](docs/speculative.md) |
| [Rank coordination](docs/ranks.md) | Two GPU ranks with synthetic hybrid weights, separate from chat serving |

Start with [the checked Linux build](docs/build.md), then run the
[CPU regressions](docs/regressions.md) or [local streaming API](docs/http.md).
The same scheduler drives the checksum mock and real GPU executor.
See the [measurement notes](notes/measurements.md) for the matched SGLang runs.
See the [protocol results](notes/protocols.md) for checked properties,
hardware evidence and remaining limits, and the [roadmap](notes/roadmap.md)
for future targets. The public Space serves chat only.

This is an independent experiment. [rattle-vllm](https://github.com/ShuoRaa/rattle-vllm)
is another Rattle inference engine. [Triton Guard](https://github.com/tgghzyh/triton-guard)
checks inference histories. The focus here is contracts on the scheduler
transitions that serve live requests.

## What is checked

[Proof boundaries and validation](notes/scheduler.md) distinguish the
machine-checked transitions from assumptions about their callers.
In particular, progress depends on servicing runnable requests and
eventually acknowledging each issued batch.

## Reproduce a run on Modal

Use a configured Modal CLI with the checked Linux executable. Use a new output
directory for each trial. GPU runs download the model inside the remote job.

```sh
modal run tools/validate.py --binary "$BINARY" --mode cpu --seeds 256 --out results/cpu
modal run tools/validate.py --binary "$BINARY" --mode gpu --out results/logits
modal run tools/validate.py --binary "$BINARY" --mode http --out results/http
```

The GPU environment is SGLang 0.5.6.post2 with Torch 2.9.1+cu129,
FlashInfer 0.5.3 and Transformers 4.57.1. The model revision is
`c1899de289a04d12100db370d81485cdf75e47ca`. The service has no
authentication and listens on loopback. It only supports greedy completion.
The Qwen3 benchmark runs on one GPU without speculation or host offload.

Use `--mode smoke` or `--mode confirm` for the [streaming comparison](docs/benchmark.md),
and `--mode radix` or `--mode radix-confirm` for the [CPU lookup comparison](docs/radix.md).
Pass `--guards /path/to/linux-bench/scripts` to record host preflight and check
for concurrent measurements. Capture stdout and keep it with the output directory.
