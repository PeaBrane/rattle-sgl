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

Today [admission, growth and rollback](src/ledger.rt) share a checked
capacity invariant. On an admitted row, Stop and retirement use the same
checked transition. It consumes the live ticket when it releases the
table. Replaying a completion against that state cannot take a peer's pin,
even when the entire table is shared. The event loop still selects the
row, supplies its demand, authenticates terminal completions and applies
output decisions. Proving that whole sequence remains open.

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

[Chat with Nemotron 3 Nano 30B](https://huggingface.co/spaces/PeaBrane/rattle-sgl) ·
[Qwen3-0.6B Lite](https://huggingface.co/spaces/PeaBrane/rattle-sgl-lite)

The [Spaces](demo/README.md) use a separate chat adapter, a checked scheduler
and Transformers on shared ZeroGPU. Nemotron replays the conversation each
turn. Lite can reuse Qwen KV pages. Quota and availability vary.

### Stream a request on Linux

Start with the [checked build](docs/build.md) and set `BINARY` to its
`sgl` executable. Use three terminals on a trusted host. The CPU worker
uses a deterministic checksum and needs only Python's standard library.
Create a virtual environment with `python3 -m venv .venv` if needed.

```sh
# 1. Start the device worker
.venv/bin/python -m serving.compute_worker --model mock --port 9011

# 2. Start the Rattle token host
"$BINARY" --serve 9010 9011

# 3. Generate six tokens from three input IDs
curl -4 -N -H 'Content-Type: text/plain' --data '6 65 66 67' http://localhost:9010/generate/1
```

Use a fresh request ID on each call. The [loopback API](docs/reactor.md)
has no authentication. For real chat, use the **Qwen3-0.6B** worker on a GPU
and add the [Rust frontend](docs/native.md). See [migration notes](docs/http.md)
for changes from the retired Python server.

## Serving paths

| Path | What runs |
| --- | --- |
| [Token host](docs/reactor.md) | One Rattle executable owns the HTTP event loop, admission, batching, dispatch, cancellation and KV page lifetimes. |
| [Rust frontend](docs/native.md) | Dynamo libraries provide HTTP, SSE, OpenEngine gRPC, templates and tokenization. Optional [Qwen tool calls](docs/agents.md) run through an external agent harness. |
| [Dynamo worker](docs/dynamo.md) | Native Rust registration and [KV publication](docs/kv-events.md) use the same [token transport](native/host/client.rs). |
| [Mini-Dynamo](docs/local-index.md) | A Rattle index per frontend scores GPU and CPU hits and queue load. Each worker revalidates the full prompt. |
| [Split serving](docs/disagg.md) | Independent prefill, decode and transfer lanes with versioned handoffs on two GPUs. |
| [HiCache](docs/hicache.md) | Unrelated requests can progress while cancelled transfers retain their pages until completion. |
| [Speculation](docs/spec-native.md) | Batched n-gram proposals with rollback and cleanup before publication. |
| [Two ranks](docs/tp_native.md) | Coordinated launch and retirement on a synthetic hybrid fixture. |

These modes have separate tests. Python workers still load weights, execute
GPU work and report completion. The [hybrid TP2](docs/hybrid-lab.md),
[MLA](docs/mla.md) and [other architecture fixtures](docs/blocks.md)
exercise selected blocks with synthetic weights. Full checkpoint support
and arbitrary combinations of serving modes remain [open](notes/roadmap.md).

## Measured performance

On one L4, an earlier build served **1.29× the request rate of SGLang
0.5.6.post2** for a single client extracting eight-digit order numbers.
Both engines produced the correct eight tokens for all 768 synthetic
messages. Each non-streaming request sent token IDs and reused a 384-token
prefix. Separate isolated runs measured **33.7% less guest CPU time per
request** and **5.5% less warm GPU memory**. Chat throughput, host RAM
savings and performance at the current tip remain unmeasured.

[Results and limits](notes/measurements.md) · [Reproduce the comparison](docs/benchmark.md) ·
[CPU regressions](docs/regressions.md) · [Protocol evidence](notes/protocols.md) ·
[Upstream design references](notes/upstream.md)

This is an independent experiment. Related work includes
[rattle-vllm](https://github.com/ShuoRaa/rattle-vllm) and
[Triton Guard](https://github.com/tgghzyh/triton-guard).
