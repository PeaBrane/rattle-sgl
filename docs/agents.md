# OpenAI Agents SDK compatibility

The smoke test connects the OpenAI Agents SDK's Chat Completions provider to
Rattle's opt-in local endpoint. The application owns the agent loop, tool
execution and tool permissions. The server renders Qwen chat history, schedules
model generation and returns tool calls through `/v1/chat/completions`.

## Run the real-model smoke test

Build the checked scheduler, then start the service on a CUDA machine with the
[Qwen backend and local weights](http.md). Use a dedicated loopback instance so
the scheduler counters describe this test. Run the server with EOS enabled.

```sh
.venv/bin/python -m serving.http_server --chat --binary /path/to/sgl \
  --model /path/to/Qwen3-0.6B --served-model-name Qwen3-0.6B --port 8000
```

In the project worktree, install the optional client dependencies from the
configured package registry. With the server running, use the exact served model
name in the client command.

```sh
uv pip install --python .venv/bin/python \
  'openai-agents==0.30.0' 'openai==3.69.1' 'httpx2==2.12.0'
.venv/bin/python -m tests.agent_client --port 8000 --model Qwen3-0.6B
```

The client uses `Runner.run()` and `Runner.run_streamed()`. Use `--mode json` or
`--mode stream` to run one variant. During execution, the client uses only the
specified loopback port, disables tracing and proxies, and supplies a dummy key.
The fixture tool reads one synthetic record held in memory. It has no access to
external services, files or commands.

Each variant starts with a fresh numeric fixture value. The first model turn
must produce a valid fixture lookup. The SDK executes it once and sends the
matching call ID and value on the second turn. The second model answer must
contain that value, which was absent from the first request. The streaming
variant also requires argument and text deltas. Each successful run prints a
JSON line with the call ID, fixture result, answer, per-turn token usage and
scheduler counter changes. Cleanup requires zero active and waiting requests,
zero pinned and committed pages, and no forward in progress. Unpinned prefix
cache entries can remain after completion.

The [GPU runner](../tools/agent_test.py) passed both transports on the
default batch worker and on the speculative worker. See the
[reproduction commands](../notes/protocols.md#reproduction).
For the required single call, the prompt supplies the opening JSON syntax.
The client requires the sole tool by name. The model generates that name,
the arguments and the closing syntax. The run does not measure spontaneous
tool selection or establish that a draft token inside a call was rolled back.
The smoke test covers one fixture call and its follow-up on the named model.
Tool prompting and parsing in the HTTP adapter and tool execution in the Python
SDK are runtime boundaries around the checked Rattle scheduler. Parallel calls,
malformed model output, cancellation and speculative rollback need dedicated
protocol tests. Broader harness and API compatibility requires separate runs.

[Pinned Agents SDK release](https://github.com/openai/openai-agents-python/releases/tag/v0.30.0) ·
[Chat Completions adapter](https://github.com/openai/openai-agents-python/blob/v0.30.0/src/agents/models/openai_chatcompletions.py)
