# Native Dynamo worker

Run the [Rust worker](../native/worker/src/main.rs) when an NVIDIA Dynamo
frontend owns routing. Dynamo's [backend runtime](https://github.com/ai-dynamo/dynamo/tree/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/backends/common)
registers the model, serves the token endpoint, and provides the publishers
for [cache events](kv-events.md) and load. The worker and the
[standalone Rust frontend](native.md) share one [Rust client](../native/host/client.rs)
for the [Rattle host](reactor.md). Pick one adapter per host. The private
request IDs are unique within an adapter process. Drain and restart the
host, adapter and device together.

Both deployments call the scheduler in the Rattle process. The Dynamo
worker reads already-tokenized requests, validates the supported options
and streams committed IDs back to Dynamo. It rechecks Stop after admission
and each read, before returning a ready token, terminal or error. Usage
counts only tokens the worker yielded. Stop or a dropped stream closes
the request socket. Rattle suppresses further publication on observing
that close and waits for outstanding device completion before page reuse.
Bytes committed earlier can still arrive. Request delivery, executor
progress, registration, event ingestion, the Rust transport and truthful
device acknowledgments remain assumptions outside the transition proofs.

The two binaries have separate Cargo locks. Dynamo 1.8 and the standalone
frontend pin different protocol versions. The stock SGLang sidecar expects
its own gRPC dialect. Dynamo's [TensorRT-LLM adapter](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/backends/trtllm/src/engine.rs#L761-L794)
expects ZMQ event discovery while this version of the [OpenEngine frontend](https://github.com/ai-dynamo/frontend-crates/blob/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f/server/src/openengine/service.rs#L707-L752)
advertises gRPC for engines implementing subscriptions. Using Dynamo's
Rust `LLMEngine` and push publisher avoids that transport mismatch.

## Build and verify on Linux

Use a [checked host](build.md), a recent stable Rust toolchain, Clang,
libclang, CMake, protoc, pkg-config and OpenSSL development headers.
The worker uses the [Tokio flags required by Dynamo](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/.cargo/config.toml#L4-L11).
For a controlled CPU test install `ai-dynamo==1.8.0` in a separate Linux
test environment with Python 3.12. The wheel supplies the stock frontend.
Keep the network and discovery directory private.

```sh
export RUSTFLAGS="--cfg tokio_unstable"
cargo test --locked --manifest-path native/worker/Cargo.toml
cargo build --locked --manifest-path native/worker/Cargo.toml
WORKER=native/worker/target/debug/rattle-worker
.venv/bin/python -m tests.dynamo_native --binary "$BINARY" --worker "$WORKER"
```

The [test](../tests/dynamo_native.py) starts the released frontend, Rust
worker and checked host. It uses a deterministic device behind the real
batch socket. It checks discovery, completions in JSON and SSE, chat,
unsupported sampling, worker block capacity and prefix hits, and the
frontend's applied store and removal counters. During a disconnect it
holds a device reply, observes cancellation with a pin outstanding, then
releases the reply and checks recovery. One worker cannot demonstrate a
routing preference across replicas. The worker unit tests separately
trigger Stop inside the poll that returns a lease, token, EOS or error.

On a CUDA host, add `--model "$MODEL"` for Qwen3-0.6B with the model
plugin's dependencies installed. That mode compares real completions to
the token host directly. Forced late completion and eviction use the
controlled device only. On one L4 the stock frontend and Rust worker
served Qwen3-0.6B chat and matched the direct host's eight-token reply
through both JSON and SSE. Each repeat hit 16 tokens. The frontend
recorded a store and the host drained with no pins or reservations.

The operator must match the device checkpoint to the registered model
and tokenizer. The device handshake checks the page layout only.
The worker distinguishes overload from an unreachable host or an
admission timeout. A malformed or interrupted stream fails separately.

## One-host deployment

Use a fresh directory for `DYN_FILE_KV` and share its path between the
worker and frontend processes. Set `MODEL` to the same local Qwen3-0.6B
directory for the device and worker. Use one process per command below
in an isolated network. The host and device listen on loopback. Discovery,
Dynamo system and transport endpoints also need network isolation.
Build the [GPU device worker](device.md#qwen3-06b-on-linux) and set
`DEVICE` and its Python environment in the device terminal. The earlier
Dynamo measurement above used the reference device.

```sh
export DYN_FILE_KV=/path/to/private/discovery
"$DEVICE" --mode compute --model "$MODEL" --port 9011
"$BINARY" --serve 9010 9011 --kv-events
DYN_SYSTEM_PORT=29501 "$WORKER" --host-port 9010 --model-path "$MODEL" \
  --served-model-name Qwen3-0.6B --namespace rattle --discovery-backend file
.venv/bin/python -m dynamo.frontend --namespace rattle --discovery-backend file \
  --http-host 127.0.0.1 --http-port 8000 --router-mode kv
```

The last command launches upstream Dynamo. Python also runs the model
plugin. There is no project Python step between the Dynamo worker and
Rattle. The worker supports greedy aggregated text generation on one
rank with at most 1,024 prompt tokens and 128 output tokens. Disaggregated
prefill/decode, CPU offload, speculation and tool parsing are separate
configurations. The [local router](local-index.md) runs independently.
