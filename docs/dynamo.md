# Native Dynamo worker

Use the [Rust worker](../native/worker/src/main.rs) with the stock NVIDIA
Dynamo frontend. Dynamo's [backend runtime](https://github.com/ai-dynamo/dynamo/tree/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/backends/common)
registers the model and provides publishers for [cache events and load](kv-events.md).
Run one adapter per host and restart it with the host and device to
preserve private request ID uniqueness.

The worker accepts pretokenized greedy aggregate requests on one rank
at the [token host limits](reactor.md#run-on-linux). It rechecks Stop after
admission and each read before yielding a token, terminal or error. Usage
counts yielded IDs. Stop or a dropped stream closes the socket and triggers
the [host's cancellation protocol](reactor.md#decisions-and-assumptions).
Registration, event ingestion and the Rust transport also remain outside
the transition proofs.

The worker and [standalone frontend](native.md) have separate Cargo locks
and protocol pins. The stock SGLang sidecar expects its own gRPC dialect.
Dynamo's [TensorRT-LLM adapter](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/backends/trtllm/src/engine.rs#L761-L794)
expects ZMQ event discovery while this version of the [OpenEngine frontend](https://github.com/ai-dynamo/frontend-crates/blob/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f/server/src/openengine/service.rs#L707-L752)
advertises gRPC for engines implementing subscriptions. Using Dynamo's
Rust `LLMEngine` and push publisher avoids that transport mismatch.

## Build and verify on Linux

Use a [checked host](build.md), a recent stable Rust toolchain, Clang,
libclang, CMake, protoc, pkg-config and OpenSSL development headers.
The worker uses the [Tokio flags required by Dynamo](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/.cargo/config.toml#L4-L11).
For the CPU harness, install `ai-dynamo==1.8.0` into the isolated Linux
Python 3.12 environment used to run the test. The wheel supplies the
stock frontend. Run both harness modes on an isolated network, keep the
discovery directory private and reserve port 29501 for the worker.

```sh
export RUSTFLAGS="--cfg tokio_unstable"
cargo test --locked --manifest-path native/worker/Cargo.toml
cargo build --locked --manifest-path native/worker/Cargo.toml
WORKER=native/worker/target/debug/rattle-worker
.venv/bin/python -m tests.dynamo_native --binary "$BINARY" --worker "$WORKER"
```

The [CPU test](../tests/dynamo_native.py) launches the released frontend,
Rust worker and checked host with a deterministic device. It checks
discovery, JSON and SSE completions, chat, unsupported sampling,
capacity, prefix hits, applied stores and removals, and recovery after a
disconnect with a pin outstanding. It uses one worker. Worker unit tests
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

Run each service in its own terminal on an isolated network, including
Dynamo's discovery, system and transport endpoints. Set `DYN_FILE_KV`
to the same fresh directory in the worker and frontend terminals. Set
`MODEL` to the same local Qwen3-0.6B directory in the worker and executor
terminals. The deployment below uses the [GPU executor and its Python
environment](device.md#qwen3-06b-on-linux). The recorded L4 test used the
reference device.

```sh
export DYN_FILE_KV=/path/to/private/discovery
"$DEVICE" --mode compute --model "$MODEL" --port 9011
"$BINARY" --serve 9010 9011 --kv-events
DYN_SYSTEM_PORT=29501 "$WORKER" --host-port 9010 --model-path "$MODEL" \
  --served-model-name Qwen3-0.6B --namespace rattle --discovery-backend file
.venv/bin/python -m dynamo.frontend --namespace rattle --discovery-backend file \
  --http-host 127.0.0.1 --http-port 8000 --router-mode kv
```

The last command launches upstream Dynamo. The [local router](local-index.md)
belongs to the standalone frontend.
