# Native serving frontend

`rattle-dynamo` serves OpenAI Completions and Chat Completions over HTTP
and SSE, plus OpenEngine v1 gRPC on the same loopback port. The pinned
[Dynamo frontend crates](https://github.com/ai-dynamo/frontend-crates/tree/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f)
handle templates, tokenization and incremental decoding. The frontend
sends token IDs over a [private transport](../native/host/client.rs) to a
[Rattle host](reactor.md), which schedules work on its device workers.

| To connect | Use |
| --- | --- |
| One host directly | [Run one model](#run-one-model) |
| Multiple hosts with GPU, CPU or peer cache hints | [Per-frontend router](local-index.md) |
| Stock NVIDIA Dynamo | [Native registration and KV publication](dynamo.md) |
| Agent clients, including the independent `rattle-agent` companion | [Agent clients and tool use](agents.md) |
| Hosted chat | [Space deployment](../demo/README.md) |

Use the published OpenEngine v1 messages from the pinned crate for gRPC.
The [CPU harness](#run-the-cpu-test) exercises control and inference on
that port. See the [protocol choices](dynamo.md#choose-an-integration)
for stock Dynamo and SGLang sidecar differences.

## Run the CPU test

From the repository root on Linux, set `BINARY` to the
[checked `sgl` executable](build.md#local-build). Use the repository
Python environment, Cargo, CMake, Clang, libclang and protoc. The
[CI recipe](../.github/workflows/ci.yml) uses Rust 1.100.1 for this crate.

```sh
cargo build --locked --manifest-path native/frontend/Cargo.toml
cargo test --locked --manifest-path native/frontend/Cargo.toml
FRONTEND=native/frontend/target/debug/rattle-dynamo
.venv/bin/python -B -m tests.native_frontend --binary "$BINARY" --frontend "$FRONTEND"
```

The test supplies a small ASCII tokenizer and a deterministic worker over
the real device socket. It uses the matching Rust gRPC client through a
Cargo test that requires the live harness. The coordinator can withhold
a reply, observe cancellation, and then let the device finish.

## Run one model

Start a [Qwen3-0.6B executor and token host](device.md#qwen3-06b-on-linux).
Set `MODEL` to that local checkpoint directory, including `tokenizer.json`
and `tokenizer_config.json`. Start the frontend in another terminal, with
the same token host port. Clients address the model by the served name.

```sh
"$FRONTEND" 9010 9020 Qwen3-0.6B "$MODEL"
```

```sh
curl -fsS http://127.0.0.1:9020/ready
curl -fsS -N -H 'Content-Type: application/json' --data \
  '{"model":"Qwen3-0.6B","temperature":0,"messages":[{"role":"user","content":"/no_think\nName three colors."}],"stream":true,"max_tokens":64}' \
  http://127.0.0.1:9020/v1/chat/completions
```

Use `GET /ready` for admission readiness. The frontend asks the token host
within a one-second deadline and returns 503 on failure. In indexed mode it
first selects a candidate. Readiness probes consume no generation IDs.
Model metadata and `/health` can remain available after a host exits.

For a text completion, send `prompt` in place of `messages` to
`/v1/completions`. Use `"stream":false` for JSON. The supported baseline
is one greedy completion per request at the [token host limits](reactor.md#run-on-linux),
with at most 1,024 prompt tokens and 128 output tokens. For functions use
the opt-in Qwen adapter below. The frontend reports eight running rows,
1,024 batched tokens and 256 blocks of 16 tokens. Upstream handlers may
normalize request fields before the adapter checks them. See the tested
completions, chat and OpenEngine exchanges below.

### Private Qwen3 tool publication experiment

Add `--qwen3-tools` to the frontend command for Chat Completions tool
publication. Send non-strict function definitions with automatic tool
selection and allow parallel calls. The pinned
[Hermes parser](https://github.com/ai-dynamo/frontend-crates/blob/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f/parsers/v2/src/unified/hermes.rs#L265-L289)
handles Qwen3's JSON envelopes and optional explicit `<think>` tags.

The [adapter](../native/frontend/src/tool_turn.rs) streams text and
reasoning separately until the first tool fragment. It holds that fragment
and the rest of the turn for the host's successful EOS and complete stream
trailer. It requires explicit closing tags, consecutive indexes, offered
names and parser completion for every call. Each envelope must contain
exactly `name` and an `arguments` object. Duplicate keys at any depth,
embedded control delimiters or a mismatch with staged argument bytes
invalidate the entire batch. After validation Dynamo receives the original
argument deltas and assigns IDs. Length exhaustion and cancellation
discard held calls.

The [upstream handler](https://github.com/ai-dynamo/frontend-crates/blob/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f/server/src/http/handlers/chat.rs#L67-L100)
does not pass tool choice or parallel-call restrictions to this hook.
It does not enforce schemas. Malformed calls are withheld, but the
[pipeline](https://github.com/ai-dynamo/frontend-crates/blob/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f/server/src/pipeline.rs#L575-L604)
can report ordinary `stop` with no calls on parser failure. Decoder errors
can also be logged and skipped upstream. Keep execution and validation
in the client. Require a successful `tool_calls` finish and, for SSE,
`[DONE]`. The existing Rattle gate decides which token IDs and terminal
are committed. The decoder, parser and turn checks are trusted Rust code.

Run the [CPU harness](#run-the-cpu-test) with the opt-in parser. The
scripted worker feeds byte-fallback tokens and holds a late completion
through cancellation. For real-model tool calls, use the
[Agents SDK test](agents.md#run-the-real-model-smoke-test).

```sh
.venv/bin/python -B -m tests.native_frontend --binary "$BINARY" --frontend "$FRONTEND" --qwen3-tools
```

## Ownership and limits

- In direct mode run one frontend per fresh token host. Restart the pair together.
  In indexed mode assign distinct frontend instances and monotonically
  increasing worker epochs. Keep direct and indexed worker pools separate. A
  private sequence ID and connection identify each attempt. Never reuse
  a public ID until previous streams and aborts have drained. The upstream
  cancellation map uses public IDs.
- Dropping the stream closes its host socket. Cancellation interrupts
  polled connects and reads. The host observes EOF as Stop. A cancelled
  stream returns a cancellation error so normal parser finalization cannot
  flush pending text. Detection requires fair polling and transport
  progress. The [token host](reactor.md#decisions-and-assumptions) owns
  physical retirement.
- The transport checks request IDs, the terminal frame and `[DONE]`.
  It allows five seconds to open the stream and 125 seconds per frame.
  The first frame can include FIFO waiting and up to eight prefill batches,
  so even timely batches can exceed the frame deadline. A timeout closes
  the stream.
- Keep the frontend and token host on trusted loopback. Their listeners
  provide neither TLS nor authentication. The Rust adapter and upstream
  libraries are trusted for transport ordering, decoder behavior and the
  frontend registry. CUDA is outside the checked transitions.
  See [the checked transitions](../notes/scheduler.md) and
  [upstream design notes](../notes/upstream.md).

## Reproduce the integration checks

The CPU harness includes the OpenEngine Abort test that standalone
`cargo test` skips. It exercises readiness, model info, token generation,
cancellation and recovery. The tool fixture checks missing arguments,
duplicate keys, truncated calls, split UTF-8 and two valid calls with
distinct IDs and arguments. A malformed second call suppresses the
entire batch. Readiness returns 503 after the token host exits.

Run the [combined test](../native/frontend/tests/indexed_tools.py) with
`ROUTE` set to the [checked route executable](build.md#local-build),
alongside its verdict, to exercise indexed tools.

```sh
.venv/bin/python -B -m native.frontend.tests.indexed_tools "$BINARY" "$ROUTE" "$FRONTEND"
```

On a CUDA machine, use the [Rust release executor](device.md#qwen3-06b-on-linux)
and a local checkpoint. The smoke test starts both servers and the executor
with the default frontend configuration. Its independent full-history
reference requires PyTorch and Transformers in the project environment.

```sh
SGL_EXECUTOR="$DEVICE" .venv/bin/python -B -m tests.native_qwen --binary "$BINARY" --frontend "$FRONTEND" \
  --model "$MODEL" --out results.json
```

## Validation

The recorded Linux Rust suite passed eleven tests. The live harness
ran the separate OpenEngine Abort test. Direct and indexed clients
exercised JSON, SSE, gRPC, cancellation and recovery.

The Linux CPU integration used the checked executable with SHA-256
`e8b1dde61406583f14cde9301478016d0920fa735d1b899c98a0dcb651c5dc08`.
It compared JSON and streamed deltas with recomputation, reused 16 tokens,
checked the chat template at the worker, and rejected a nonzero temperature.
The HTTP disconnect and gRPC Abort each retained the outstanding pin
until the device reply. Server and model info, token generation, a
post-abort text request and EOS usage passed. Final counters were six
terminal decisions, two cancellations and zero pins, commitments or
outstanding work. This deterministic test measures no throughput.

A second Linux build repeated the CPU suite, then ran the stripped
development binary (SHA-256
`f43ceb73bc9915e14169f2974302736c65a6896104616a7175e4bef8833d5347`)
with Qwen3-0.6B at `c1899de289a04d12100db370d81485cdf75e47ca` on one L4.
That run used the earlier Python model worker. The server took token IDs
for cold JSON and text for warm SSE. Both
outputs matched the decoded six-token greedy reference computed without
a cache. The second request hit 144 of 150 prompt tokens. Chat returned
the correct sum of 17 and 26 and included an empty `<think>` block in
the content. That run used the default frontend without the opt-in parser.
All three requests ended with zero pins and zero outstanding work.
Only the CPU run exercised gRPC and cancellation through this frontend.
See [the benchmark prerequisites](benchmark.md) before timing this path.
