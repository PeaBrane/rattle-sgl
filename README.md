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

The running server uses [checked dispatch](src/row.rt) and a
[shared Stop and completion path](src/stream_gate.rt). An
[AnTT proof](proofs/History.antt) composes those decisions over a single
request's history. Once stopped, it cannot commit new output. A
[second proof](src/peer_trace.rt) covers a peer that pins the same prefix
and writes its own page while cancellation is in flight. A duplicate
receipt cannot spend that peer's ticket.

The [shared ownership contracts](proofs/Shared.antt) connect prefix grants,
growth and late release for two overlapping tables. See [admission and
routing under pressure](docs/pressure.md) for the assumptions, the opt-in
one-request bypass and the adaptive local, peer and split policies.

The [caller obligations](notes/scheduler.md) still matter. The event loop
must select the right row, supply truthful completion fences, apply each
decision once and maintain the cache. The full concurrent server remains
an open proof target.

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
and Transformers on shared ZeroGPU. Nemotron starts with [Auto tools](demo/README.md#optional-tools-on-nemotron)
for search, reading a result, calculations, exchange rates, weather and local time.
File questions require explicit selection.
It rebuilds model state on each pass. Lite can reuse Qwen KV pages. Quota
and availability vary.

### Stream a request on Linux

Start with the [checked build](docs/build.md#local-build) and set `BINARY` to its
`sgl` executable. Use three terminals on a trusted host. The default
Rust worker uses a deterministic checksum and needs no GPU or Python.

```sh
# 1. Start the device worker
cargo build --locked --release --manifest-path native/executor/Cargo.toml
native/executor/target/release/sgl-executor --model mock --port 9011

# 2. Start the Rattle token host
"$BINARY" --serve 9010 9011

# 3. Generate six tokens from three input IDs
curl -4 -N -H 'Content-Type: text/plain' --data '6 65 66 67' http://localhost:9010/generate/1
```

Use a fresh request ID on each call. The [loopback API](docs/reactor.md)
has no authentication. For real chat, use the [Qwen3-0.6B device worker](docs/device.md) on a GPU
and add the [Rust frontend](docs/native.md). See [migration notes](docs/http.md)
for changes from the retired Python server.

## Serving paths

| Path | What runs |
| --- | --- |
| [Token host](docs/reactor.md) | One Rattle executable owns the HTTP event loop, admission, batching, dispatch, cancellation and KV page lifetimes. |
| [Device worker](docs/device.md) | Rust handles the device protocol, packed batches, stream fences, host copies, speculative cleanup and optional NIXL transfers. |
| [Rust frontend](docs/native.md) | Dynamo libraries provide HTTP, SSE, OpenEngine gRPC, templates and tokenization. Optional [Qwen tool calls](docs/agents.md) run through an external agent harness. |
| [Dynamo worker](docs/dynamo.md) | Native Rust registration and [KV publication](docs/kv-events.md) use the same [token transport](native/host/client.rs). |
| [Mini-Dynamo](docs/local-index.md) | Each indexed frontend uses one concurrent compressed radix tree to score GPU and CPU hits against queue pressure. Workers revalidate the prefix. |
| [Split serving](docs/disagg.md) | Decode keeps completed pages by default. A short append can run locally. A longer extension pulls missing history to prefill and sends back the new KV. |
| [HiCache](docs/hicache.md) | Overlap CPU spills and restores with forward work. With `--peer`, the router can also suggest a direct fetch from another worker's CPU cache on a trusted network. |
| [Speculation](docs/spec-native.md) | Batched n-gram proposals with rollback and cleanup before publication. |
| [Two ranks](docs/tp_native.md) | Coordinated launch and retirement on a synthetic hybrid fixture. |

The [checked dispatch function](src/schedule.rt) selects the next action for
each row in the shared request loop. With [`--serve-split-peer`](docs/disagg.md#cross-process-peer-hicache),
one scheduler coordinates separate prefill and decode processes. Each
has a host cache. Decode can restore its own pages and handle short appends.
For longer prompts, prefill can reuse local or peer pages, compute the
suffix and hand the new KV to decode. Optional writebacks can finish after
the response while the scheduler retains their page pins.
The native worker embeds a Python/PyTorch
model for weights, tensors, CUDA graphs and forward execution. Python device
adapters remain as comparison implementations. The [hybrid TP2](docs/hybrid-lab.md),
[MLA](docs/mla.md) and [other architecture fixtures](docs/blocks.md)
exercise selected blocks with synthetic weights. Full checkpoint support
and arbitrary combinations of serving modes remain [open](notes/roadmap.md).

## Measured performance

The [native executor pilot](notes/measurements.md#native-executor-concurrency-pilot)
compared Qwen3-0.6B on one L4 with SGLang at one and four clients,
generating 16 or 32 tokens. All 800 responses matched the expected text.
The largest throughput difference coincided with noisy baseline repeats.
We need more pairs to establish a speedup.

On one L4, an earlier build served **1.29× the request rate of SGLang
0.5.6.post2** for a single client extracting eight-digit order numbers.
Both engines produced the correct eight tokens for all 768 synthetic
messages. Each non-streaming request sent token IDs and reused a 384-token
prefix. Separate isolated runs measured **33.7% less guest CPU time per
request** and **5.5% less warm GPU memory**. Chat throughput and host RAM
savings remain unmeasured.

In a separate [worker comparison](notes/measurements.md#native-device-worker)
on one L4, both workers extracted all 80 order numbers correctly. Warm
streaming throughput was similar at 140.3 output tokens/s with the Rust
worker and 138.4 with its Python predecessor.

[Continuous integration](docs/build.md#continuous-integration) ·
[Results and limits](notes/measurements.md) · [Reproduce the comparison](docs/benchmark.md) ·
[CPU regressions](docs/regressions.md) · [Protocol evidence](notes/protocols.md) ·
[Upstream design references](notes/upstream.md)

This is an independent experiment. Related work includes
[rattle-vllm](https://github.com/ShuoRaa/rattle-vllm) and
[Triton Guard](https://github.com/tgghzyh/triton-guard).
