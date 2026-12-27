# Dynamo Rust frontend for the checked token host

This standalone frontend supplies HTTP, SSE, OpenEngine v1 gRPC, templates,
tokenization and incremental decoding through pinned [Dynamo frontend crates](https://github.com/ai-dynamo/frontend-crates/tree/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f).
It uses the [token transport](../native/host/client.rs) to reach a private
[Rattle host](reactor.md), optionally choosing one through its
[local index](local-index.md). For stock Dynamo registration, KV events
and protocol differences, see the [Dynamo worker](dynamo.md). The
[public Space](../demo/README.md) uses its own adapter.

## Run the CPU test

Use Linux, the [checked executable](build.md) and Rust with Cargo.
The test environment used Rust 1.100.1 on Debian bookworm with CMake,
Clang, libclang and protoc. Build from the repository root.

```sh
cargo test --locked --manifest-path native/frontend/Cargo.toml
cargo build --locked --manifest-path native/frontend/Cargo.toml
FRONTEND=native/frontend/target/debug/rattle-dynamo
.venv/bin/python -m tests.native_frontend --binary "$BINARY" --frontend "$FRONTEND"
```

The test supplies a small ASCII tokenizer and a deterministic worker over
the real device socket. It uses the matching Rust gRPC client through a
Cargo test that requires the live harness. The coordinator can withhold
a reply, observe cancellation, and then let the device finish.

## Run one model

Start a [Qwen3-0.6B executor and token host](device.md#qwen3-06b-on-linux).
Pass the token port, combined HTTP and gRPC port, served model name, and
model directory. The frontend reads the tokenizer and template files.

```sh
"$FRONTEND" 9010 9020 Qwen3-0.6B "$MODEL"
```

```sh
curl -N -H 'Content-Type: application/json' --data \
  '{"model":"Qwen3-0.6B","temperature":0,"prompt":"Three colors are","stream":true,"max_tokens":12}' \
  http://localhost:9020/v1/completions
```

Use `GET /ready` for admission readiness. The frontend asks the token host
within a one-second deadline and returns 503 on failure. In indexed mode it
first selects a candidate. Readiness probes consume no generation IDs.
Model metadata and `/health` can remain available after a host exits.

The frontend supports single-prompt greedy generation at the
[token host limits](reactor.md#run-on-linux) and reports eight running
rows, 1,024 batched tokens and 256 blocks of 16 tokens. Use the fields
covered by the tests. Upstream can normalize or omit request fields
before the adapter sees them. The validation below covers specific
completions, chat and OpenEngine exchanges.

### Private Qwen3 tool publication experiment

Add `--qwen3-tools` to the frontend command for controlled Chat
Completions clients. Use Qwen3's JSON envelopes, optional explicit `<think>` tags,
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
This experiment adds no formal proof of tool validity or model accuracy.

Run the [CPU harness](#run-the-cpu-test) with the opt-in parser. The
scripted worker feeds byte-fallback tokens and holds a late completion
through cancellation. For real-model tool calls, use the
[Agents SDK test](agents.md#run-the-real-model-smoke-test).

```sh
.venv/bin/python -m tests.native_frontend --binary "$BINARY" --frontend "$FRONTEND" --qwen3-tools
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

For the Qwen smoke test, the harness launches both servers and a
PyTorch reference worker without the opt-in tool parser.

```sh
.venv/bin/python -m tests.native_qwen --binary "$BINARY" --frontend "$FRONTEND" \
  --model "$MODEL" --out results.json
```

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
