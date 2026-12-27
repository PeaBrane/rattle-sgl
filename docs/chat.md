# Local Chat Completions

Use the opt-in `--chat` route with the [local HTTP server](http.md), a
[checked scheduler](build.md) and Qwen3-0.6B weights. The server binds to
loopback without authentication. The harness owns tool execution, permissions
and the agent loop. The public demo is separate.

```sh
.venv/bin/python -m serving.http_server --binary /path/to/sgl \
  --model /path/to/Qwen3-0.6B --served-model-name Qwen3-0.6B --chat
```

Leave EOS enabled. Mock mode and `--ignore-eos` reject chat requests.
Configure the client for Chat Completions at `http://127.0.0.1:8000/v1`.
See the [Agents SDK test](agents.md) for a two-turn client with a fixture tool.

```sh
curl -sS -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model":"Qwen3-0.6B",
    "messages":[{"role":"user","content":"Look up record blue using lookup_fixture."}],
    "tools":[{"type":"function","function":{
      "name":"lookup_fixture","description":"Return a numeric fixture code.",
      "parameters":{"type":"object","properties":{"record":{"type":"string"}},
        "required":["record"],"additionalProperties":false}}}],
    "tool_choice":{"type":"function","function":{"name":"lookup_fixture"}},
    "parallel_tool_calls":false,"stream":true,"stream_options":{"include_usage":true}
  }'
```

## Supported requests

`POST /v1/chat/completions` accepts a single text conversation. Pass the
full history on each turn. Append the returned assistant message including
its function calls, then a `tool` message for each result. Use the exact call
ID as `tool_call_id`. Results must cover all pending calls exactly once.
Qwen's [template](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/tokenizer_config.json)
renders adjacent results positionally, so the adapter restores call order
before tokenization. Thinking is disabled.

- Generation is greedy. If supplied, `temperature` must be zero, `n` must be
  one, `store` must be false and `model` must match the served name.
- Set either `max_tokens` or `max_completion_tokens`. The default is 512 or
  the remaining capacity, whichever is smaller. The rendered prompt plus all
  but the last requested token must fit the context and KV pool.
- `tools` accepts function definitions with typed object parameters.
  `tool_choice` supports `none`, `auto`, `required` and a named function.
  `parallel_tool_calls` defaults to true. Setting it false permits at most
  one call. For a required or named call with parallel calls disabled,
  the adapter supplies the opening tool tag and JSON syntax up to the
  first character of the name. The model generates the name, arguments
  and closing syntax. The server checks choices and supported schema constraints
  after generation, even for `strict: true`. Unsupported schema keywords
  fail request validation. There is no token-level constraint engine.
- Each completion has one ID shared by its `X-Request-ID` header and all
  chunks. The optional `request_id` uses the [local server rules](http.md)
  and shares the active ID namespace with other routes. To cancel, close
  the connection or use `DELETE /v1/chat/completions/{id}`.

## When a tool call is ready

JSON responses include `choices[0].message`, a finish reason and token usage.
The scheduler counts emitted token IDs, including tool syntax and excluding
the stop token. With `stream: true`, read server-sent events through
`data: [DONE]`. The first delta sets the assistant role. With tools disabled,
text deltas follow as complete characters become available. With tools enabled,
the server buffers the entire turn through EOS or the length limit. A malformed
second call invalidates the first. This delays text and argument deltas.

For each validated call, the first delta carries its index, ID and function
name. Concatenate subsequent argument strings by index, then parse the
assembled JSON. Follow the [OpenAI function calling protocol](https://developers.openai.com/api/docs/guides/function-calling/)
and apply client-side authorization and validation before executing anything.
Act only after a successful `tool_calls` finish and complete stream. Plain text
finishes with `stop` or `length`. Requesting `stream_options.include_usage`
adds a final usage chunk with empty `choices`.

Invalid model output, including a call cut off by a token limit, yields
HTTP 422. Cancellation yields 409 and worker failure yields 503. After SSE
headers have been sent, these errors appear in a JSON data frame with an
`error` field followed by
`[DONE]`, without a success finish. Discard partial results on any error or
disconnect. Retrying creates a new generation and can produce new call IDs.

## Validation and trust boundaries

```sh
.venv/bin/python -m tests.tool_calls
.venv/bin/python -m tests.chat
.venv/bin/python -m tests.chat --binary /path/to/sgl
```

The HTTP tests use scripted UTF-8 bytes over loopback. Both paths exercise
the real HTTP adapter and `Serving` queues, including concurrent JSON and SSE,
split delimiters, parallel calls, invalid batches, cancellation before EOS,
disconnect and request ID reuse during an outstanding write. The last command
uses the compiled scheduler and additionally checks chunked prefill, prefix
hits, released reservations and page accounting. Real model ability and SDK
behavior need the [separate harness run](agents.md).

The handler reads only committed `Driver.complete` events. Unfinished prefill
chunks carry no output. Cancellation retires the HTTP request immediately
while the scheduler retains pages until any outstanding write returns.
Python request handling, tokenizer, [parser](../serving/tool_calls.py), model
execution and client permissions remain trusted runtime boundaries. These
fixtures do not establish speculative rollback or a proof of tool execution.
