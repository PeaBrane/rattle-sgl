# OpenAI Agents SDK compatibility

The unmodified OpenAI Agents SDK calls `/v1/chat/completions` through
the private [Qwen3 tool adapter](native.md#private-qwen3-tool-publication-experiment).
Qwen3-0.6B generates the full tool envelope with automatic selection.
The SDK owns the agent loop and executes one in-memory fixture. The test
offers one non-strict function with `/no_think` and a 128-token limit.
The harness must authorize calls and validate arguments before execution.
[Public Nemotron chat](../demo/README.md#optional-tools-on-nemotron) has
a separate Python adapter. Auto runs up to four independent read-only calls
in one round. Explicit selection limits the turn to one tool.

## Run the real-model smoke test

On a CUDA machine, prepare a [checked host](build.md), the
[frontend binary](native.md#run-the-cpu-test) and a local Qwen3-0.6B directory.
The harness starts the reference PyTorch worker, host and private frontend
with `--qwen3-tools`. The `both` option runs ordinary and speculative
serving sequentially on one GPU.

```sh
uv pip install --python .venv/bin/python \
  'openai-agents==0.30.0' 'openai==3.69.1' 'httpx2==2.12.0'
.venv/bin/python -B -m tests.native_agents --binary "$BINARY" --frontend "$FRONTEND" \
  --model "$MODEL_DIR" --native both
```

Both launchers default to `--native base`. Select `--native spec` for the
speculative host alone. The [Modal runner](../tools/agent_test.py) requires
`--frontend`, an adjacent `receipt.json` identifying the compatible frontend
by SHA-256, a matching host `.verdict` and a fresh output directory. It uses
a remote L4 and incurs GPU usage.

```sh
modal run tools/agent_test.py --binary "$BINARY" --frontend "$FRONTEND" \
  --native both --out results/sdk-native
```

For an already running, dedicated instance, pass the frontend port and
the token host port serving `/metrics`. Add `--native-spec` for
the speculative host. Use `--mode json` or `--mode stream` for one transport.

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
controlled worker. SDK execution and wire validation stay in the harness.

[Pinned Agents SDK release](https://github.com/openai/openai-agents-python/releases/tag/v0.30.0) ·
[Chat Completions adapter](https://github.com/openai/openai-agents-python/blob/v0.30.0/src/agents/models/openai_chatcompletions.py)

## Recorded native SDK result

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
