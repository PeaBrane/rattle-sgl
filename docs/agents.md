# Agent clients and tool use

The inference server and the [optional `rattle-agent` companion](../native/agent/README.md)
run as independent processes. The companion supplies the CLI and a shared
turn loop for the Space bridge. Its provider client sends streaming Chat
Completions over HTTP. Run it against the [Rust frontend](native.md#run-one-model)
or a compatible provider. The companion guide has the checked controller
build, interactive commands and CPU replay.

For a first connection to a local Qwen3-0.6B frontend, use the served model
name and a base URL ending in `/v1`. Set the answer cap to the host's limit.
`AGENT` and `CONTROLLER` are the CLI and checked controller executables
from the companion build.

```sh
"$AGENT" --controller "$CONTROLLER" --base-url http://127.0.0.1:9020/v1 \
  --model Qwen3-0.6B --max-tokens 128 --no-tools --prompt "Name three colors."
```

For local tool use, start the frontend with `--qwen3-tools`, remove
`--no-tools` and add `--plan-tokens 128`. The frontend publishes structured
calls. The companion authorizes and executes its calculator. The
[public Nemotron demo](../demo/README.md#optional-tools-on-nemotron) has
its own offer list and deployment constraints.

## OpenAI Agents SDK compatibility

The unmodified OpenAI Agents SDK is a separate client. The GPU test below
sends `/v1/chat/completions` through the
[Qwen3 tool adapter](native.md#private-qwen3-tool-publication-experiment).
Qwen3-0.6B generates the full tool envelope with automatic selection.
The SDK owns the loop and executes one in-memory fixture. The client
offers one non-strict function with `/no_think` and a 128-token limit.
Results here cover that SDK path. See the companion guide for evidence
from the `rattle-agent` CLI and its controller.

## Run both clients on CPU

Serving CI starts the [Rust frontend](native.md#run-the-cpu-test) and
[checked host](build.md) on loopback. The CLI calls its calculator. The
SDK runs the same fixture as the GPU test in both JSON and streaming modes.
The scripted device reads each follow-up from the host's paged token history
and answers with the tool result bound to the call ID. Both clients check
prefix reuse and an idle host after completion. This tests tool execution
and transport with synthetic tokens. It cannot evaluate model tool choice.

With the four executables built, run from the repository root.

```sh
uv pip install --python .venv/bin/python \
  'openai-agents==0.30.0' 'openai==3.69.1' 'httpx2==2.12.0'
.venv/bin/python -B -m tests.agent_stack --binary "$BINARY" --frontend "$FRONTEND" \
  --agent "$AGENT" --controller "$CONTROLLER"
```

## Run the real-model smoke test

From the repository root on a CUDA machine, prepare a [checked host](build.md),
the [frontend binary](native.md#run-the-cpu-test) and a local Qwen3-0.6B
checkpoint with tokenizer assets. Set `DEVICE` to the
[Linux release executor](device.md#qwen3-06b-on-linux). The launcher
starts the Rust worker, checked host and frontend with `--qwen3-tools`.
`both` runs ordinary and speculative serving sequentially on one GPU.

```sh
uv pip install --python .venv/bin/python \
  'openai-agents==0.30.0' 'openai==3.69.1' 'httpx2==2.12.0'
SGL_EXECUTOR="$DEVICE" .venv/bin/python -B -m tests.native_agents --binary "$BINARY" --frontend "$FRONTEND" \
  --model "$MODEL" --native both
```

`--native base` is the default. Select `--native spec` for the speculative
host. The optional [Modal runner](../tools/agent_test.py) uses a remote L4
and incurs GPU usage. It expects an L4-image-compatible frontend with an
adjacent `receipt.json` containing `compatible` and its `sha256`, a host
with the matching `.verdict`, a Linux release executor and a fresh output directory.

```sh
modal run tools/agent_test.py --binary "$BINARY" --frontend "$FRONTEND" \
  --executor "$DEVICE" --native both --out results/sdk-native
```

To test a running, otherwise idle instance started with `--qwen3-tools`,
pass the frontend port and the token host port serving `/metrics`.
Add `--native-spec` for a speculative host. Use `--mode json` or
`--mode stream` to select one transport.

```sh
.venv/bin/python -m tests.agent_client --port 9020 --host-port 9010 --model Qwen3-0.6B
```

## What the test checks

The client uses `Runner.run()` and `Runner.run_streamed()` with tracing and
proxies disabled, a dummy key and only the specified loopback routes.
Each run starts with a fresh number absent from the first request. The
[wire probe](../tests/native_wire.py) forwards the original bytes to the
SDK and checks the call ID, name, exact arguments, successful `tool_calls`
finish and, for SSE, `[DONE]` before allowing the lookup. Duplicate JSON
keys invalidate the exchange.

The SDK must execute the fixture once, append the matching call ID and
result to the conversation, then return that number in the model's answer.
The streaming variant also reconstructs the arguments and answer from
deltas. Each successful run prints a JSON line with both turns' usage and
wire summaries, prefix hits, and host counters showing zero outstanding
work. The speculative run also requires proposals. Aggregate counters
cannot locate an accepted or rejected draft inside a particular call.

The [scripted frontend checks](native.md#private-qwen3-tool-publication-experiment)
exercise parallel calls, malformed second calls and cancellation with a
controlled worker. Keep tool authorization and argument validation in
the client before execution.

[Pinned Agents SDK release](https://github.com/openai/openai-agents-python/releases/tag/v0.30.0) ·
[Chat Completions adapter](https://github.com/openai/openai-agents-python/blob/v0.30.0/src/agents/models/openai_chatcompletions.py)

## Recorded native SDK result

These L4 runs used the Rust frontend and the earlier Python model worker.
With the stricter envelope checks, all four JSON or SSE and ordinary or
speculative combinations passed on an L4. Each completed two turns and one
fixture execution with the fresh number in the final answer after trimming
whitespace. Each host reused 688 prompt tokens and drained all tickets,
reservations and pins. Speculation proposed 95 tokens and accepted 27.

### Earlier results

`sdkNative1` passed the same four cases on one L4 with Agents SDK 0.30.0,
OpenAI client 3.69.1 and Qwen3-0.6B at
`c1899de289a04d12100db370d81485cdf75e47ca`. Each host finished with four
terminal decisions, 688 reused prompt tokens and zero live tickets, pins
or commitments. Speculation proposed 92 tokens and accepted 28 across four
generations.

The [older SDK runs](../notes/protocols.md) used the retired Python
`--chat` server and standalone `--spec` controller option. They forced a
named tool and supplied the opening JSON syntax. Keep those results
separate from the native automatic-choice run.
