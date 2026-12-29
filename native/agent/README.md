# Optional agent harness

The CLI and Space bridge share a [Rattle turn controller](../../protocols/agent/src/turn.rt),
a [Tokio adapter](src/turn.rs) and a [streaming provider](src/provider.rs).
The CLI offers a checked-arithmetic calculator over signed 64-bit integers.
It cannot run a shell or read files as tools.

See the [real Nemotron replay](../../demo/README.md#real-model-replay-on-an-a100)
for the Space calculator path and a live CLI steering test. The separate
[standalone controller replay](../../protocols/agent/test_turn.py) exercises
stale and duplicated events directly.

## Who decides what runs next?

One private [Rattle process](../../protocols/agent/src/main.rt) owns each
turn. It reads one event at a time and replies with the next action.
Tokio can run four tools concurrently while Rattle tracks which results
are still owed. The last receipt can start another plan only when the
first batch finished and the caller allowed two rounds. An empty plan
goes straight to the answer.

Suppose a correction arrives with two tools outstanding. The controller
fences the old attempt. Rust drops its local futures and reports the drain.
Rattle then advances the generation and starts the replacement with the
original round limit. A Stop accepted during the drain ends the turn
instead. No network or GPU operation runs inside the checked transition.
The private process can sleep on its input pipe without blocking Tokio
or another turn.

## Run

From the repository root on Linux, use the [pinned build setup](../../docs/build.md#local-build)
and a fresh output directory. Build the controller and client from the
same revision. The new action replies are incompatible with the previous
phase acknowledgements and a mixed pair fails closed. Point the CLI at the
[Rust frontend](../../docs/native.md#run-one-model) or an OpenAI-compatible
Chat Completions endpoint supporting streaming and structured tool calls.

```sh
tools/build_protocols.sh "$RATTLE_CHECKOUT" "$OUT" agent
cargo build --locked --manifest-path native/agent/Cargo.toml --bin rattle-agent
native/agent/target/debug/rattle-agent --controller "$OUT/agent" \
  --base-url http://127.0.0.1:9020/v1 --model Qwen3-0.6B \
  --plan-tokens 128 --max-tokens 128 \
  --prompt "Use calculator to multiply 381 by 57."
```

For the native Qwen3 server, enable `--qwen3-tools` on the frontend.
The example caps both requests at the token host's 128-token limit.
Omit `--prompt` for interactive mode. For authentication, pass
`--api-key-env NAME` with the name of an existing environment variable.
Only send credentials to a trusted endpoint. The client disables proxies
and redirects. The controller gets an empty environment.

| Input | Effect |
| --- | --- |
| Plain text | Start a turn or queue a follow-up. At most eight wait in FIFO order. |
| `/steer TEXT` | Replace the active attempt with the original prompt plus corrections. At most three per turn. |
| `/stop` | Cancel the active turn. Queued prompts remain. |
| `/fork NAME`, `/switch NAME` | While idle, copy and enter a branch or switch to an existing one. Up to 16 including `main`. |
| `/quit` | Stop the session, dropping queued prompts. EOF drains the queue. |

Answers stream on stdout. Status goes to stderr. Wait for `started` before
sending controls. The reader binds them to the active turn when it reads
a complete line. An accepted steer fences the old attempt. `steer applied`
means the replacement context is ready. Stop can win between the two.
Previously printed text remains onscreen. Only a successful attempt
updates history. A full output queue fails the session. Exit waits up to
500 ms for writers to drain.

## Limits and guarantees

* Each attempt allows two plans of up to four calls each. Calls require
  unique IDs per batch, contiguous indices, flat JSON arguments, a
  `tool_calls` finish and `[DONE]`. The default adapter runs futures
  concurrently and joins successes and failures in index order. The
  answer uses a separate request even for an empty plan. `--no-tools`
  goes straight to answering.
* Defaults are `--plan-tokens 256`, `--max-tokens 512` and
  `--timeout-ms 60000` across provider and tool waits, including steers.
  The provider enforces token limits. Each controller exchange has its own
  two-second bound. `--max-context-bytes 65536` budgets the JSON message array.
  Compaction keeps instructions, the newest turn with its tool dependencies
  and a suffix of complete turns. Branches share immutable history until
  edited. Physical prefix reuse depends on the provider.
* Rattle checks the action for each event, including phase, epoch, tool
  slots and permission to publish. Once the controller grants a reasoning
  close or an answer delta, it rejects further reasoning in that attempt.
  The provider must separate reasoning from answer text correctly.
  A queued Stop takes effect when the
  controller accepts it. Already published text can still be in transit.
  Rust binds each stream and result to the right operation, parses the
  wire and enforces deadlines. Local quiescence means the old provider
  stream or tool future can no longer publish here. External effects may
  persist. The inference server owns GPU completion and KV retirement.
  Transport, tools, model behavior and end-to-end progress remain trusted.

## CPU replay

Use the same controller binary and the repository Python environment.
The providers in these tests are deterministic loopback fixtures.

```sh
.venv/bin/python -B protocols/agent/test_turn.py "$OUT/agent"
RATTLE_AGENT_CONTROLLER="$OUT/agent" cargo test --locked \
  --manifest-path native/agent/Cargo.toml --all-targets -- --include-ignored
.venv/bin/python -B native/agent/tests/provider.py \
  --binary native/agent/target/debug/rattle-agent --controller "$OUT/agent"
```
