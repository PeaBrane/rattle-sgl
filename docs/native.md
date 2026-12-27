# Dynamo Rust frontend for the checked token host

This experimental path uses [Dynamo frontend crates](https://github.com/ai-dynamo/frontend-crates/tree/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f)
and the [Rattle token server](reactor.md). The frontend handles HTTP, SSE,
OpenEngine v1 gRPC, templates, tokenization and incremental decoding. The
Rattle process owns requests, batches, publication decisions and logical KV
lifetimes. A replaceable worker owns physical tensors and execution.

The frontend connects to a trusted host over loopback or consults its own
[local index](local-index.md) before selecting one. It does not need
a Python HTTP server, the Dynamo runtime, or a Rattle library export.
The OpenEngine API is distinct from the SGLang sidecar RPC service. Use
the [native Rust worker](dynamo.md) for Dynamo registration and KV events.
Both binaries share the same [token transport](../native/host/client.rs).
The public Spaces use their own adapter.

## Run the CPU test

Use Linux, the [checked executable](build.md) and Rust with Cargo.
The test environment used Rust 1.100.1 on Debian bookworm with CMake,
Clang, libclang and protoc. Build from the repository root.

```sh
cargo build --locked --manifest-path native/frontend/Cargo.toml
FRONTEND=native/frontend/target/debug/rattle-dynamo
.venv/bin/python -m tests.native_frontend --binary "$BINARY" --frontend "$FRONTEND"
```

The test supplies a small ASCII tokenizer and a deterministic worker over
the real device socket. It uses the matching Rust gRPC client through a
Cargo test that requires the live harness. The coordinator can withhold
a reply, observe cancellation, and then let the device finish.

## Run one model

Start a matching worker and token host as in [the token server guide](reactor.md).
Use a local Qwen3-0.6B model directory on the GPU host. The frontend only reads
its tokenizer and template files. Specify the token port, combined HTTP
and gRPC port, served model name, and tokenizer directory.

```sh
"$FRONTEND" 9010 9020 Qwen3-0.6B "$MODEL"
```

```sh
curl -N -H 'Content-Type: application/json' --data \
  '{"model":"Qwen3-0.6B","temperature":0,"prompt":"Three colors are","stream":true,"max_tokens":12}' \
  http://localhost:9020/v1/completions
```

Use `GET /ready` for admission readiness. The frontend probes a token host
with a one-second deadline and returns 503 when the probe fails. Indexed
mode asks its local index for a candidate first. Neither probe consumes a
generation ID. The model list and `/health` can remain available after a
host exits.

The private pilot supports single-prompt greedy generation with up to
1,024 prompt tokens and 128 output tokens. Server metadata reports eight
running rows, 1,024 batched tokens and 256 blocks of 16 tokens. Use the
tested fields only. The upstream frontend can normalize or omit request
fields before the adapter sees them. No claim of general OpenAI, tool,
schema or Anthropic compatibility on this path.

### Private Qwen3 tool publication experiment

Add `--qwen3-tools` after the tokenizer directory only for controlled
Chat Completions clients. This leaves the default frontend and Spaces
unchanged. Use Qwen3's JSON envelopes, optional explicit `<think>` tags,
non-strict function definitions, automatic tool selection and parallel
calls allowed. The pinned [Hermes parser](https://github.com/ai-dynamo/frontend-crates/blob/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f/parsers/v2/src/unified/hermes.rs#L265-L289)
handles this format. The upstream Qwen3-Coder grammar expects XML.

The [adapter](../native/frontend/src/tool_turn.rs) streams text and
reasoning separately until the first tool fragment. It holds that fragment
and the rest of the turn for the host's successful EOS and complete stream
trailer. It requires explicit closing tags, consecutive indexes, offered
names and parser completion for every call. Each envelope must contain
exactly `name` and an `arguments` object. Duplicate keys at any depth,
embedded control delimiters or a mismatch with staged argument bytes
invalidate the entire batch. Only then
does Dynamo receive the original argument deltas and assign IDs. A length
limit discards held calls. Cancellation is an engine error or a dropped
stream, so the parser cannot normally flush its tail. Bytes committed
before a cancellation can still arrive.

The [upstream handler](https://github.com/ai-dynamo/frontend-crates/blob/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f/server/src/http/handlers/chat.rs#L67-L100)
does not pass tool choice or parallel-call restrictions to this hook.
It does not enforce schemas. Malformed calls are withheld, but the
[pipeline](https://github.com/ai-dynamo/frontend-crates/blob/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f/server/src/pipeline.rs#L575-L604)
can report ordinary `stop` with no calls on parser failure. Decoder errors
can also be logged and skipped upstream. Keep execution and validation
in the client. Require a successful `tool_calls` finish and, for SSE,
`[DONE]`. The existing Rattle gate decides which token IDs and terminal
are committed. The decoder, parser and turn checks are trusted Rust code.
This experiment adds no formal proof of tool validity or model accuracy.

Run the Rust tests and scripted worker against the same binaries as above.
The worker feeds byte-fallback tokens and holds a late completion through
cancellation. It exercises the serving path without model inference.

```sh
cargo test --locked --manifest-path native/frontend/Cargo.toml
.venv/bin/python -m tests.native_frontend --binary "$BINARY" --frontend "$FRONTEND" --qwen3-tools
```

For the GPU check start with free ports and no separate model processes.
The harness launches both servers and the PyTorch worker itself.

```sh
.venv/bin/python -m tests.native_qwen --binary "$BINARY" --frontend "$FRONTEND" \
  --model "$MODEL" --out results.json
```

## Ownership and limits

- In direct mode run one frontend per fresh token host. Restart the pair together.
  In indexed mode assign distinct frontend instances and monotonically
  increasing worker epochs. Keep direct and indexed worker pools separate. A
  private sequence ID and connection identify each attempt. Never reuse
  a public ID until previous streams and aborts have drained. The upstream
  cancellation map uses public IDs.
- Dropping the stream closes its host socket. A polled cancellation
  interrupts connect and reads. The host observes EOF as Stop. A cancelled
  stream returns a cancellation error so normal parser finalization cannot
  flush pending text. Physical retirement still requires a worker fence.
  Bytes already committed can still arrive. There is no bound on time from
  a remote disconnect to its detection without fair polling and transport
  progress.
- HTTP 200 alone is insufficient. A stream must have matching request
  IDs, a valid terminal frame and a complete end marker. An idle worker
  loss can still surface on the next batch. A failed host must be replaced
  with a fresh pool. Frontend model metadata is static and cannot certify
  worker readiness.
- The frontend allows five seconds to open the token stream and 125
  seconds per frame. The first frame can include FIFO waiting and up to
  eight prefill batches. A healthy but slow request can exceed this
  deadline even while each batch meets the worker's 120-second deadline.
  A timeout closes the stream and gives no permission to reuse KV pages.
- The Rust adapter and upstream libraries are trusted. No proof covers
  transport ordering, decoder behavior, the complete live registry or
  CUDA. Keep both listeners private. No TLS or authentication is configured.
  See [the checked transitions](../notes/scheduler.md) and
  [upstream design notes](../notes/upstream.md).

## Validation

Eleven Rust tests passed on Linux. The live harness separately ran the
gRPC Abort test that the standalone suite skips. Direct and indexed
clients exercised JSON, SSE, gRPC, cancellation and recovery. With a
scripted worker, a malformed second call suppressed the first as well.
The fixture covered missing arguments, duplicate keys, truncation, split
UTF-8 and two valid calls with distinct IDs and argument values. The
frontend also returned 503 for readiness after the token host exited.

Run the [combined test](../native/frontend/tests/indexed_tools.py) with
the checked route executable next to its verdict.

```sh
.venv/bin/python -B -m native.frontend.tests.indexed_tools "$BINARY" "$ROUTE" "$FRONTEND"
```

### Previous builds

The CPU integration used the checked executable with SHA-256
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
The server took token IDs for cold JSON and text for warm SSE. Both
outputs matched the decoded six-token greedy reference computed without
a cache. The second request hit 144 of 150 prompt tokens. Chat returned
the correct sum of 17 and 26 and included an empty `<think>` block in
the content. That run used the default frontend without the opt-in parser.
All three requests ended with zero pins and zero outstanding work.
Only the CPU run exercised gRPC and cancellation through this frontend.
See [the benchmark prerequisites](benchmark.md) before timing this path.
