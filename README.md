# rattle-sgl

**A full-stack LLM server and an independent agent harness.** Run either
on its own, or connect them over streaming OpenAI Chat Completions.

[Chat with Nemotron 3 Nano 30B](https://huggingface.co/spaces/PeaBrane/rattle-sgl) ·
[Qwen3-0.6B Lite](https://huggingface.co/spaces/PeaBrane/rattle-sgl-lite) ·
[Documentation](docs/README.md) · [Build on Linux](docs/build.md) · [Run the CLI](native/agent/README.md)

| Start here | What you can do |
| --- | --- |
| [Serve a model](docs/native.md#run-one-model) | Put an HTTP/SSE or OpenEngine gRPC frontend in front of a Rattle scheduler and a separate model worker. Start with the [CPU walkthrough](#stream-a-request-on-linux) or [Qwen3 on a GPU](docs/device.md). |
| [Use the agent](native/agent/README.md) | Point `rattle-agent` at this server or another compatible endpoint. Stream answers, run calculator calls, steer a turn, queue a follow-up or fork a conversation. [Other agent clients](docs/agents.md) can use the same server. |
| [Split the work](docs/disagg.md#cross-process-peer-hicache) | Run prefill and decode in separate GPU processes. Reuse local and peer CPU caches, transfer the missing pages and compute the remaining suffix. |
| [Route across replicas](docs/local-index.md) | Give each frontend its own KV index, or [register a worker with Dynamo](docs/dynamo.md). Workers revalidate cached prefixes. |

## Why verify serving decisions?

Our goal is a high-performance inference server with a formally verified
control plane. We use Rattle and AnTT where a decision can affect another
request. The same principle applies to an agent deciding whether a tool
result still belongs to the active turn.

Consider a user pressing **Stop** while the GPU is writing a KV page.
The server must stop committing output immediately. The outstanding
kernel or transfer still owns the page. Giving it to another request
before the last write completes can corrupt that request's answer.
Cancellation and physical retirement need separate transitions.

We want each step in the running server to establish the next step's
preconditions, from admission to the last page release. A late receipt
must leave a successor untouched. In the agent, a correction must prevent
the old stream from publishing new text, even if the provider keeps sending it.

| Boundary | What is checked | What still depends on the caller |
| --- | --- | --- |
| [Server](notes/scheduler.md) | [Dispatch](src/row.rt), [Stop and completion](src/stream_gate.rt), [single-request histories](proofs/History.antt) and [selected overlapping page owners](proofs/Shared.antt). | Correct row and page identity, truthful completion fences and bookkeeping across arbitrary interleavings. |
| [Agent](protocols/agent/src/turn.rt) | The next action for each turn, including tool rounds, dispatch, publication, replacement after a steer and termination. | Rust binds HTTP streams and tool replies to the right turn, parses untrusted data and enforces deadlines. A local Stop cannot undo an external action. |

The proofs cover each component separately. End-to-end progress
requires fair service and eventual completion or confirmed safe failure.
[CPU replays](docs/build.md#continuous-integration) test the integration.
Model behavior, transport and GPU kernels remain outside the proofs.

The scheduler and agent use [AnTT Systems](https://github.com/PeaBrane/antt-systems)
for weighted accounting, shared page ownership and retirement, admission
traces, work bounds and stale-event fencing.
See [how those proofs connect to the server](docs/systems.md).

## Try it

The [public Spaces](demo/README.md) use the same [Rust executor and Rattle chat lane](demo/README.md#run-the-chat-lane-locally)
as local chat. ZeroGPU supplies a temporary GPU grant. Nemotron uses a [pinned release of the shared harness](demo/README.md#shared-harness)
for [Auto tools](demo/README.md#optional-tools-on-nemotron) and optional thinking.
It rebuilds model state on each pass. Lite can reuse Qwen KV pages.
See [hosted checks](demo/README.md#validation-on-the-public-space) and
[real-model replay](demo/README.md#real-model-replay-on-an-a100) for coverage.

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

### Connect the companion to an existing model

With the [pinned Rattle toolchain](docs/build.md#prepare-the-toolchain),
set `RATTLE` to its checkout, `BASE_URL` to a streaming Chat Completions
base URL ending in `/v1`, and `MODEL` to the served name. For the
[local frontend](docs/native.md#run-one-model), these are
`http://127.0.0.1:9020/v1` and `Qwen3-0.6B`.

```sh
out=$(mktemp -d)
tools/build_protocols.sh "$RATTLE" "$out/controller" agent
cargo run --locked --manifest-path native/agent/Cargo.toml --bin rattle-agent -- \
  --controller "$out/controller/agent" --base-url "$BASE_URL" --model "$MODEL" \
  --max-tokens 128 --no-tools
```

Send a prompt. While it streams, try `/steer Answer in one sentence` or
`/stop`. Once idle, use `/fork short` to try a different follow-up.
See the [CLI guide](native/agent/README.md) for calculator calls and authentication.

## Serving paths

| Path | What runs |
| --- | --- |
| [Token host](docs/reactor.md) | One Rattle executable owns the HTTP event loop, admission, batching, dispatch, cancellation and KV page lifetimes. |
| [Device worker](docs/device.md) | Rust handles the device protocol, packed batches, stream fences, host copies, speculative cleanup and optional NIXL transfers. |
| [Rust frontend](docs/native.md) | Dynamo libraries provide HTTP, SSE, OpenEngine gRPC, templates and tokenization. Optional [Qwen tool calls](docs/agents.md) run through the companion or a third-party harness. |
| [Dynamo worker](docs/dynamo.md) | Native Rust registration and [KV publication](docs/kv-events.md) use the same [token transport](native/host/client.rs). |
| [Mini-Dynamo](docs/local-index.md) | Each indexed frontend uses one concurrent compressed radix tree to score GPU and CPU hits against queue pressure. Workers revalidate the prefix. |
| [Split serving](docs/disagg.md) | Decode keeps completed pages by default. A short append can run locally. A longer extension pulls missing history to prefill and sends back the new KV. |
| [HiCache](docs/hicache.md) | Overlap CPU spills and restores with forward work. With `--peer`, the router can also suggest a direct fetch from another worker's CPU cache on a trusted network. |
| [Speculation](docs/spec-native.md) | Batched n-gram proposals with rollback and cleanup before publication. |
| [Two ranks](docs/tp_native.md) | Coordinated launch and retirement on a synthetic hybrid fixture. |

See [admission under pressure](docs/pressure.md) for FIFO and the optional
work limit on requests that can bypass a blocked head.

For example, in [split mode with peer caches](docs/disagg.md#cross-process-peer-hicache),
the [scheduler](src/schedule.rt) can finish a response while optional
writebacks are still running. It keeps the relevant page pins until
the copies complete.

For BF16 Qwen3-0.6B, the [Rust backend](docs/device.md#python-free-qwen-worker)
loads the checkpoint, runs cuBLAS and CUDA graphs, and moves KV without
Python. Transformers provides an independent test reference. The worker
supports the [two-batch pipeline](docs/device.md#two-batches-in-flight) with
checked slot addresses and event-fenced replies. The [hybrid TP2](docs/hybrid-lab.md),
[MLA](docs/mla.md) and [other architecture fixtures](docs/blocks.md)
exercise selected blocks with synthetic weights. Nemotron 3 Nano 30B uses
a single BF16 lane with attention, convolution, recurrent state and routed experts.
Batched hybrid serving and arbitrary combinations of serving modes remain [open](notes/roadmap.md).

## Measured performance

The [native executor pilot](notes/measurements.md#native-executor-concurrency-pilot)
compared Qwen3-0.6B on one L4 with SGLang at one and four clients,
generating 16 or 32 tokens. All 800 responses matched the expected text.
The largest throughput difference coincided with noisy baseline repeats.
We need more pairs to establish a speedup.

On one L4, an earlier build with the Python device worker served **1.29× the request rate of SGLang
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
