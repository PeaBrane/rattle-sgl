# rattle-sgl

We're building a high-performance LLM inference engine with a serving
control plane formally verified in Rattle and AnTT. We choose what to
verify by asking which decisions can break another request. The goal
is for the running server to make those decisions through checked code.

Consider a user pressing **Stop** while the GPU is writing a KV page.
The server must stop committing output immediately. The outstanding
kernel or transfer still owns the page. Giving it to another request
before the last write completes can corrupt that request's answer.
Cancellation and physical retirement need separate transitions.

**Our central verification goal is to connect those transitions.** Follow
one request from admission through scheduling and issue, then cancel it
and let the worker report completion late. Each step in the actual server
should establish the next step's preconditions while preserving the same
ownership invariant. A stale completion must leave a successor untouched.
Once all users of the allocation finish, the matching completion should
retire the request exactly once, assuming fair service and eventual delivery.
Today the [checked reservation logic](src/ledger.rt) counts overlap
directly on the live page table, grows it as pages are assigned, and
retires it against a matching ticket. The caller still has to supply
the right request, original demand and evidence that every user has
finished. The integrated proof of that sequence is open.

That distinction shapes our work on admission and scheduling, asynchronous
request lifetimes, KV ownership, distributed handoffs, speculative commit
and routing. Keeping models in Python and PyTorch lets us reuse the model
ecosystem, GPU kernels, communication libraries and profiling tools.

| Evidence | Scope today |
| --- | --- |
| [Proved transitions](notes/scheduler.md) | Admission and pin accounting on real page tables, ticket resolution, chunk progress and selected [protocol decisions](notes/protocols.md). |
| [Tested integration](docs/reactor.md) | HTTP/SSE scheduling, cancellation, stale replies and drain. Other serving modes have separate tests. |
| Assumptions | The caller supplies coherent state and truthful completion fences. Progress needs fair service and terminating device work. |
| Open goals | Composition over the whole control plane and competitive [end-to-end performance](notes/measurements.md). Model quality, foreign code, transports and GPU kernels are outside the proof. |

## Try it

[Nemotron 3 Nano 30B chat](https://huggingface.co/spaces/PeaBrane/rattle-sgl) ·
[Qwen3 Lite](https://huggingface.co/spaces/PeaBrane/rattle-sgl-lite) ·
[Deployment and validation](demo/README.md) ·
[Synthetic TP2 hybrid test](docs/hybrid-lab.md) ·
[DeepSeek-V3 attention test](docs/mla.md) ·
[Attention, hybrid, sparse, FP8 and distributed expert tests](docs/blocks.md)

The public demo runs a checked Rattle scheduler with native Transformers
on free ZeroGPU. The default Nemotron replays full history each turn.
Lite can reuse Qwen KV pages. The private performance and distributed
serving paths below target Qwen3-0.6B.

The private [token server](docs/reactor.md) runs the scheduler inside
the Rattle HTTP event loop. A [Rust frontend](docs/native.md) uses
Dynamo's HTTP, OpenEngine gRPC, rendering and tokenizer libraries.
For a Dynamo deployment, the [Rust worker](docs/dynamo.md) registers the
same token host and publishes its acknowledged cache pages. Both builds
use the [same Rust client](native/host/client.rs) for generation and
cancellation. The [split host](docs/disagg.md) runs the same Rattle
registry and scheduler across two GPUs. The [HiCache host](docs/hicache.md)
can schedule unrelated requests while GPU and host memory exchange KV
pages. Python runs the model and physical copy operations. The original
single-slot workers remain separate reference configurations.

| Serving path | What it exercises |
| --- | --- |
| [Rust frontend](docs/native.md) | Real Qwen3-0.6B JSON, SSE and chat on one L4. OpenEngine gRPC and cancellation with a controlled CPU worker. |
| [Dynamo](docs/dynamo.md) | Rust registration and [KV publication](docs/kv-events.md). Stock Dynamo 1.8 served Qwen3-0.6B chat, JSON and SSE on one L4. A controlled worker exercises cancellation and eviction. |
| [Mini-Dynamo](docs/local-index.md) | One local Rattle index per native frontend, queue pressure, GPU and CPU hints, full worker revalidation |
| [Chat Completions](docs/chat.md) | Greedy Qwen tool calls with an [OpenAI Agents SDK client](docs/agents.md) |
| [Concurrent prefill and decode](docs/disagg.md) | Rattle dispatches four independent lanes, orders copies, fences cancellation and gates shared page publication. |
| [Asynchronous HiCache](docs/hicache.md) | The token host schedules compute, spill and restore separately. Cancelled copies retain both endpoints until completion. |
| [Speculative batches](docs/spec-native.md) | The host verifies n-gram proposals and waits for rejected slots to be cleared before exposing the accepted prefix. |
| [Two-rank host](docs/tp_native.md) | The host orders collectives and waits for both ranks to release their work before retiring a row. |
| [Single-request workers](docs/http.md#optional-workers) | [Two-GPU prefill and decode](docs/disagg.md), [host offload](docs/hicache.md) or [greedy speculation](docs/speculative.md) |
| [Rank coordination](docs/ranks.md) | Two GPU ranks with synthetic hybrid weights, plus [expert dispatch and combine](docs/blocks.md#expert-parallel-dispatch-and-combine) with cancellation |

Start with [the checked Linux build](docs/build.md), then run the
[CPU regressions](docs/regressions.md) or [local streaming API](docs/http.md).
The same scheduler drives the checksum mock and real GPU executor.
On one L4, the single-engine stack served **1.29× the request rate of
SGLang 0.5.6.post2** with one client extracting eight-digit order numbers.
Both engines gave the correct answer for all 768 timed messages and
reused 384 prompt tokens per request. With each engine running alone
on the same workload, Rattle used **33.7% less guest CPU time per request**
and **5.5% less warm GPU memory**. The [measurement notes](notes/measurements.md)
identify the measured builds, controls, failed comparisons and limits.
Chat throughput and physical host RAM savings remain open.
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
directory for each trial. Checkpoint runs download weights inside the remote job.
The [synthetic layer tests](docs/blocks.md) generate their weights on the worker.

```sh
modal run tools/validate.py --binary "$BINARY" --mode cpu --seeds 256 --out results/cpu
modal run tools/validate.py --binary "$BINARY" --mode gpu --out results/logits
modal run tools/validate.py --binary "$BINARY" --mode split --out results/split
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
