# Serve with stock NVIDIA Dynamo

`rattle-worker` registers a Rattle token host with the unmodified NVIDIA
Dynamo frontend. Dynamo handles discovery, the public API and routing. The
[Rust worker](../native/worker/src/main.rs) implements the pinned Dynamo
`LLMEngine` backend interface, passes token IDs to the private host and
pushes [GPU cache events and load](kv-events.md) through Dynamo's runtime.
The host owns scheduling, cancellation and KV lifetime decisions.

## Choose an integration

| Integration | Interface | Evidence |
| --- | --- | --- |
| `dynamo.frontend` + `rattle-worker` | Dynamo Rust backend registration and rank-zero push KV events | Stock Dynamo 1.8.0 with one Rattle host |
| [Standalone `rattle-dynamo`](native.md) | OpenAI HTTP/SSE and OpenEngine v1 gRPC. Optional [local router](local-index.md) per frontend. | CPU integration tests for HTTP and gRPC. Qwen3 HTTP smoke test. |
| Stock SGLang sidecar | `sglang.api.v1` generation gRPC and a separate ZMQ KV event feed | Requires a separate adapter and interoperability test. |

The Rust worker and standalone frontend have separate Cargo locks and
upstream pins. For stock Dynamo use the native backend registration shown
here. The pinned TensorRT-LLM adapter expects ZMQ discovery, and the
pinned OpenEngine frontend advertises gRPC for engines implementing
subscriptions. [Dynamo backend pin](https://github.com/ai-dynamo/dynamo/tree/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/backends/common) ·
[TensorRT-LLM event discovery](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/backends/trtllm/src/engine.rs#L761-L794) ·
[OpenEngine event discovery](https://github.com/ai-dynamo/frontend-crates/blob/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f/server/src/openengine/service.rs#L707-L752)

## Build and verify on Linux

Build from the repository root. Set `BINARY` to the
[checked `sgl` executable](build.md#local-build). The
[CI recipe](../.github/workflows/ci.yml) uses Rust 1.100.1, Clang, libclang,
CMake, protoc, pkg-config, OpenSSL and libudev development headers, and
the Dynamo 1.8.0 wheels in a Python 3.12 environment. The worker build
requires `--cfg tokio_unstable`. Keep the test network isolated and port
29501 free for the worker's system endpoint.

```sh
export RUSTFLAGS="--cfg tokio_unstable"
cargo test --locked --manifest-path native/worker/Cargo.toml
cargo build --locked --manifest-path native/worker/Cargo.toml
WORKER=native/worker/target/debug/rattle-worker
uv pip install --python .venv/bin/python ai-dynamo==1.8.0 ai-dynamo-runtime==1.8.0
.venv/bin/python -B -m tests.dynamo_native --binary "$BINARY" --worker "$WORKER"
```

The [CPU test](../tests/dynamo_native.py) launches the released frontend,
Rust worker and checked host with a deterministic device. It checks
discovery, JSON and SSE completions, chat, unsupported sampling,
capacity, prefix hits, applied stores and removals, and recovery after a
disconnect with a pin outstanding. It uses one worker. Worker unit tests
trigger Stop inside the poll that returns a lease, token, EOS or error.

On a CUDA host, set `SGL_EXECUTOR` to the absolute path of the
[Linux release executor](device.md#qwen3-06b-on-linux) and add
`--model "$MODEL"` to the test command. The recorded L4 run used the
earlier Python model worker to serve Qwen3-0.6B
chat and matched the direct host's eight-token completion through both
JSON and SSE. Each repeat hit 16 tokens. Dynamo recorded a store and the
host drained with zero pins and reservations. Forced late completion and
eviction use the controlled CPU device.

## One-host deployment

Run each command in its own terminal in order. Isolate Dynamo's
discovery, system and transport endpoints. Export `DYN_FILE_KV` to the
same fresh private directory in both Dynamo terminals. Use the same
local checkpoint directory as `MODEL` for model execution and registration.
The device handshake checks page layout. Matching the checkpoint and
tokenizer is an operator obligation. `DEVICE` is the
[GPU executor](device.md#qwen3-06b-on-linux).

```sh
"$DEVICE" --mode compute --model "$MODEL" --port 9011
"$BINARY" --serve 9010 9011 --kv-events
DYN_FILE_KV=/path/to/private/discovery DYN_SYSTEM_PORT=29501 "$WORKER" \
  --host-port 9010 --model-path "$MODEL" \
  --served-model-name Qwen3-0.6B --namespace rattle --discovery-backend file
DYN_FILE_KV=/path/to/private/discovery .venv/bin/python -m dynamo.frontend \
  --namespace rattle --discovery-backend file \
  --http-host 127.0.0.1 --http-port 8000 --router-mode kv
```

Once Dynamo discovers the model, send a greedy chat request to its port.

```sh
curl -fsS -N -H 'Content-Type: application/json' --data \
  '{"model":"Qwen3-0.6B","temperature":0,"messages":[{"role":"user","content":"/no_think\nName three colors."}],"stream":true,"max_tokens":64}' \
  http://127.0.0.1:8000/v1/chat/completions
```

## Worker behavior

The adapter accepts pretokenized greedy aggregate requests on one rank at
the [token host limits](reactor.md#run-on-linux). Run one adapter per token
host and restart it with the host and device to preserve private ID
uniqueness. Request failures distinguish overload, an unreachable host,
admission timeout and a malformed or incomplete stream.

The adapter rechecks Stop after admission and each read before yielding a
token, terminal or error. Usage counts yielded IDs. Stop and stream drop
close the socket and trigger the [host cancellation protocol](reactor.md#decisions-and-assumptions).
Registration, event delivery and the Rust transport remain trusted
integration code.
