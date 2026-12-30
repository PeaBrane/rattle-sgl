# Rattle Chat

The public Spaces and local chat call the same [Rust executor](../native/executor)
and [checked Rattle scheduler](../notes/scheduler.md). The repository also provides
a [token server](../README.md#serving-paths) and an optional
[agent harness CLI](../native/agent/README.md). The CLI can use
the Rust frontend or another compatible streaming Chat Completions server.

## Try chat in your browser

- [Rattle Chat](https://huggingface.co/spaces/PeaBrane/rattle-sgl) serves
  NVIDIA Nemotron 3 Nano 30B A3B BF16 at `bf77c3174f68ad409e1c2aa60daeb46e32d1c606`.
  It offers tools and configurable thinking.
- [Rattle Chat Lite](https://huggingface.co/spaces/PeaBrane/rattle-sgl-lite)
  serves Qwen3-0.6B BF16 at `c1899de289a04d12100db370d81485cdf75e47ca`.
  It offers direct chat and can reuse a recent session's authorized KV prefix.

Open the Space on the Hub for the visitor ticket handoff. The direct app
URL uses the anonymous pool. Both Spaces use pinned safetensors and
native greedy decoding. Each serves one fixed model.

Send a message to stream the answer. Use **Stop** to interrupt the turn or
open **Engine** to see the current request's measurements. Nemotron's
**Thinking** selector starts at **Off**. When reasoning text arrives, a
collapsed **Thinking…** row appears. Expand it during or after generation.
Waiting for the model or selecting tools has its own status. Only the
answer enters the next turn's history.

Replies render a Markdown subset as text nodes and fixed DOM elements.
Model HTML and links stay inert. Only provider links in the separate
sources panel are clickable. User messages render as plain text.

## Run the chat lane locally

Use a Linux x86-64 CUDA host with an SM80 or later GPU, PyTorch 2.9.1,
Transformers 5.5.4, the Hub client and a [checked scheduler](../docs/build.md).
Set `BINARY` to the scheduler. The first invocation downloads the pinned
checkpoint. The Nemotron BF16 weights alone need about 60 GB of GPU memory.

```sh
cargo build --release --locked --manifest-path native/executor/Cargo.toml
.venv/bin/python -m runtime --scheduler "$BINARY" --model qwen --prompt 'What is a prefix cache?'
.venv/bin/python -m runtime --scheduler "$BINARY" --model nemotron --thinking low --prompt 'What is a prefix cache?'
```

For agent tools add `--bridge /path/to/rattle-space --controller /path/to/agent --tool auto`
using a matching pair. The local CLI accepts a single turn. Applications can
retain a [Lane](../runtime/chat.py) across turns for Qwen reuse. The CLI
omits the hosted timeout. The [Space](space/app.py) connects the same
[client](../runtime/engine.py) over a private socket during a GPU grant.

The Rust crate builds both the worker executable and `libsgl_executor.so`.
Qwen uses the standard compute backend in both. The Nemotron checkpoint
currently requires the single-lane library interface. PyTorch places
its immutable tensors on the GPU and keeps them alive. Rust validates
their layout, owns mutable state and dispatches CUDA for all 52 layers.
Python handles the tokenizers, ticket exchange, output policy, tool adapters
and grant transport. No model forward runs in Python. The checked scheduler
decides admission, page access, cancellation and publication. The
[reference test](../tests/nemo_parity.py) runs Transformers in a separate process.

## Shared harness

The [hosted release](#validation-on-the-public-space) pins the earlier
controller and bridge together. In the current source, the
[controller chooses the next action](../native/agent/README.md#who-decides-what-runs-next)
for both clients. Upgrade the two executables together. The private pipe
protocol changed, while the public chat API stayed the same.

In the Nemotron Space, the Gradio gateway starts one `rattle-space`
harness process per turn. That process shares the turn loop and streaming
HTTP client with `rattle-agent`, the standalone CLI. It consults a separate
Rattle controller process and streams generation from the Space inference
process through a per-turn `127.0.0.1` `/v1/chat/completions` endpoint. The
endpoint uses a fresh bearer capability passed over the launch pipe. The
browser uses `/chat` and `/stop`. The inference side retains the visitor's
ZeroGPU context, scheduler and device worker. An allowlisted tool helper
receives calls through a private Unix socket. Lite uses the direct scheduler path.

The Space allows one active turn and one optional planning pass followed
by an answer pass within the same GPU grant. Browser Stop suppresses
further updates and asks the harness to cancel. A lookup already authorized
can still reach its provider. Stop cannot undo a remote action.
Steering, queued follow-ups and conversation forks are CLI features. See
the [harness usage and limits](../native/agent/README.md#run) for running
the CLI independently of the Space.

## Optional tools on Nemotron

**Auto** starts selected. Try “What time is it in Tokyo, what’s the weather
there, and about how much is a 10 km taxi ride in USD?” The answer streams
below an expandable list of results and sources. Ordinary questions have
no tool panel. Choose **Off** for a single model pass without tool access.
Off survives New chat on the same page. Reloading restores Auto.

1. Nemotron sees the latest question and plans zero to four independent calls
   as a JSON array of string pairs. The Space buffers the plan through EOS.
2. The app validates the complete list, allowed names, shapes, inputs and
   duplicates before any external call. At most one web search or page read
   is allowed. Independent providers run concurrently. Calls for the same
   city share geocoding, and conversions share a dated exchange-rate table.
3. Nemotron sees the conversation and ordered tool results, including
   unavailable items. It answers once. It cannot use a result to start
   another call. An empty plan goes straight to the original conversation.

Auto normally uses two model passes. For common English greetings, writing
requests without a lookup and phrases such as “do not use tools”, the server
skips planning and answers directly. These shortcuts can miss other phrasings.
Use **Off** to guarantee no tools. The tool picker also lets you choose
one function explicitly. In that mode, the Space prefills the opening XML
tags and requires the model to generate the argument and closing tags.
File search always requires an explicit selection. HTTP clients opt into
Auto by sending `"tool": "auto"`. Omitting the field keeps tools off.

| Selection | Example | What leaves the Space |
| --- | --- | --- |
| Web search | When did Apollo 11 land? | A generated query goes to [Tavily keyless](https://docs.tavily.com/documentation/keyless), with English Wikipedia as a limited fallback. |
| Read top result | Read about hydrogen and explain its atomic number. | The same query route requests page text or a Wikipedia introduction. The model receives one passage, up to 1,400 characters. The server never follows a supplied URL. |
| Calculator | Convert 12 mi to km. Add 30 days to 2028-02-01. | Nothing. Arithmetic, unit conversions and ISO date calculations run locally. |
| Search file | What is the lighthouse code? | Nothing. The browser sends the text to this Space. Keyword matching selects up to two passages. |
| Weather or local time | What time is it in Kyoto, Japan? | A city goes to [Open-Meteo](https://open-meteo.com/). Weather also sends the resolved coordinates. |
| Currency and Tokyo taxi estimates (Auto) | Convert 350 EUR to USD. Estimate a 5 km ride in Tokyo. | The Space fetches the [ECB daily table](https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml) without sending amounts or chat text. |

The [Tokyo fare table](https://www.taxi-tokyo.or.jp/english/call/pricelist.html)
covers a standard car in the 23 wards. This distance-only estimate uses the
upper tariff effective April 20, 2026 for trips up to 20 km. It excludes
congestion, waiting, surcharges, tolls and fees. The tool returns yen if
the exchange rate is unavailable. The [ECB rates](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html)
are indicative. The adapter rejects rates older than five days.

File search takes a single UTF-8 TXT, Markdown, CSV or JSON file up to 128 KiB.
The browser resends its text on each file question until switching tools or
starting a new chat. The app keeps no file index. Answer text can still quote
the file in conversation history. Use public data only. Weather and local time
are for this [noncommercial demo](https://open-meteo.com/en/terms). Summaries
adapt Open-Meteo data and [GeoNames](https://www.geonames.org/) locations under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

A malformed or truncated plan cannot start a lookup. The answer gets a
fresh prefill in the same 35-second grant. Tool validation screens some
common sensitive patterns before lookups. This filter can miss private
information. Never send secrets. Verify citations, city matches and
estimates against the separate results panel.

Provider requests have fixed HTTPS destinations, deadlines, cooldowns and
response limits. They use no credentials. Stop ends the wait and suppresses
the answer but cannot retract a query already sent. In-flight network threads
keep their provider slot until they finish. Parsing, retrieval and tool side
effects are outside the scheduler proof. In the harness, the
[Rattle controller](../protocols/agent/src/turn.rt) checks phase, epoch,
tool slots and publication permission. The adapters bind real streams and
tool results to those operations. GPU completion and KV retirement remain
the inference process's responsibility.

## Request and trust boundaries

The Gradio Server application accepts one active turn and rejects overlap
with HTTP 429. The body limit is 32 KiB (288 KiB for file search including
JSON escaping), the conversation limit is six turns and 4,096 characters,
and each pass accepts at most 1,024 prompt tokens. Lite allows 128 output
tokens. Nemotron allows 384 answer tokens and a separate 128-token planner.

Thinking is off by default. Low, Medium and High reserve another 48, 96 or
192 tokens plus the closing delimiter. The [pinned template](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/bf77c3174f68ad409e1c2aa60daeb46e32d1c606/chat_template.jinja)
opens the reasoning span. The current source prefers a sentence or line
break within the last eight tokens of that allowance. At that boundary,
the hard cap, early EOS or the time cutoff, it sends token 13 through the
scheduler so the model sees the close. A natural close takes precedence.
The answer keeps its own cap. Unused reasoning capacity never requires an
extra forward after the last answer token. The cold scheduler grows to at
most 101 logical pages. Lite keeps its 80-page backing.

Nemotron streams one reasoning span and one answer. The adapter holds
incomplete tags across tokens, ignores redundant closing tags and suppresses
reopened reasoning, including nested spans. An unclosed span stays hidden.
Only the body of a response wrapper is shown. A turn with no usable answer
reports an error.

After a forced close the model can still write notes. The adapter buffers
ambiguous text until the model opens a response wrapper or the turn finishes.
A late reasoning close discards the preceding buffered text. Plain answers
after a forced close can therefore appear all at once. Stop discards any
unpublished text. The controller checks that classified reasoning cannot
resume after a close or answer delta. Tag recognition and interpretation of
untagged prose are outside the proof. The browser labels forced closes and pauses the
animation after three seconds without new reasoning text. Only rendered
answer content qualifies a turn for history and first-answer timing.

Both passes share a soft cutoff 28 seconds after the first model token.
The demo ends reasoning with 10 seconds left on that clock and marks
time-limited answers. GPU startup, prefill and slow steps can still exhaust
the 35-second grant. The caps are upper bounds.
A visitor sends the whole conversation on each request. Random IDs are
in-memory capabilities for Stop and session continuity. Avoid sensitive
content. This public demo provides no user authentication or durable history.

The [checked Rattle scheduler](../notes/scheduler.md) from the original
serving release (SHA-256 prefix `89d67925`) issues a ticket, token chunk
and page IDs before each forward. The GPU worker streams output through
the Spaces SDK and receives plans over a private Unix socket. Only the
inference process communicates with the scheduler. Stop can win through the final device
acknowledgment and export. A finished request rejects late Stop.

Nemotron processes the entire prompt on the first ticket. A single
hybrid cache holds attention, convolution and recurrent state until the
end of each pass. The next pass gets a fresh scheduler and full prefill.
An attention-only snapshot cannot certify a hybrid continuation. There
are no cross-turn hits and the Engine panel hides cache reuse.

On Lite, successful turns scatter the new KV into 80 host pages of 16
tokens each. The next grant gathers the authorized prefix.
Switching sessions, expiry after three idle minutes, errors and cancellation
discard the lane. On Stop the outstanding write is acknowledged before the
scheduler's zero-pin check. The browser stops displaying the stream
immediately. GPU allocation and a running forward may still take time to
return. These integration behaviors are tested. The Rattle proofs cover
selected scheduler transitions, excluding Python, IPC, GPU kernels and
platform availability. There is no cross-worker cache service.

The Engine panel shows the latest scheduler counts and, on Lite, cache
reuse at admission. First answer is measured in the browser from submit
through visible answer text, including visitor handoff, GPU wait, tool
work and any reasoning. The server rate divides output tokens after the
first by the time between the first and latest emissions. The output
count includes enabled reasoning and its delimiter and excludes tool
planning.

## CPU replay

The action protocol was exercised on Linux with the checked controller,
the CLI and the Space bridge. A scripted device covered a calculator
call, separate reasoning and answer streams, Stop, recovery and CLI
steering. All eight scheduler requests retired cleanly. This run used
synthetic tokens.

Run from the repository root. Use the project `.venv` and existing binaries
from the [scheduler build](../docs/build.md#local-build) and
[agent controller build](../native/agent/README.md#run). Build the Space
bridge from `native/agent/Cargo.toml` with `--bin rattle-space`.

```sh
node --test demo/*.test.mjs
.venv/bin/python -B -m unittest discover -s demo -p 'test_*.py'
RATTLE_SPACE_TEST_BINARY="$SPACE_BRIDGE" \
  RATTLE_AGENT_TEST_BINARY="$CONTROLLER" \
  RATTLE_CHAT_TEST_BINARY="$BINARY" \
  .venv/bin/python -B -m unittest demo.test_agent_e2e demo.test_provider.Inference demo.test_webtool
```

`SPACE_BRIDGE`, `CONTROLLER` and `BINARY` point to `rattle-space`, the
Rattle `agent` controller and the `sgl` scheduler, respectively. Replay
uses real subprocesses and loopback HTTP with a scripted model and a
simulated visitor grant. It exercises tool result binding, reasoning
budget, Stop, late ticket retirement and recovery. The checked CI job
downloads only the pinned Nemotron chat template from the model repository
and verifies its SHA-256 before rendering it with Jinja2. To exercise the
same path locally, install Jinja2 and set `RATTLE_NEMOTRON_TEMPLATE` to
that file. Without it, local tests use a JSON fixture. Token counts remain
synthetic in both cases. Hosted model behavior and Hub quota attribution
require separate checks.

## Real model replay on an A100

The [pinned Rust library](space/device.py) matched all 50 greedy token IDs
across two [Nemotron parity](../tests/nemo_parity.py) runs on an A100 80 GB.
Transformers 5.5.4 and PyTorch 2.9.1 supplied the independent BF16 reference.
One run covered 1, 16 and 33 tokens, the other 512 and 1,024. Each prompt
had four fixed decode inputs and a repeat after discarding a different
history. This checks token choices, with no claim of logit equality.
A separate native capacity check advanced a 1,024-token prompt through
577 more inputs to the 1,601-token state limit.

With the checked scheduler, both models answered `Paris` twice. Lite
reused 16 of 30 tokens on its second turn. Nemotron started cold each
time. With low thinking and the calculator selected, Nemotron called
the helper for 77 × 53 and answered `4081`. All five turns ended with
zero active, waiting, pinned and committed counts. These runs used
the shared chat engine outside the ZeroGPU grant wrapper.

### Earlier release

The Linux release from [`36e2398`](https://github.com/PeaBrane/rattle-sgl/tree/36e2398)
ran five cases against the 52-layer BF16 checkpoint on one A100 80 GB.
The run used the Space forward pass without the ZeroGPU decorator, the
private loopback provider, checked scheduler and turn controller. The CLI
case used a test listener that accepted successive requests.

| Case | Observed result |
| --- | --- |
| Explicit calculator | Nemotron requested 77 × 53. The helper returned the result and the answer was `4081`. |
| Low thinking | The response used 51 output tokens including the reasoning span and delimiter. The visible answer was `43` for 17 + 26. |
| Stop | The count ended after `1` with a cancelled terminal event. |
| Recovery | A fresh turn returned `43`. |
| Interactive CLI | A steer interrupted a count after `1`. The replacement answered `MARIGOLD`, followed by `43` on the next turn. The CLI reported one applied steer. |

All eight scheduler requests ended with zero active, waiting, pinned and
committed counts. This tests the model and process boundary on a dedicated
GPU. It does not measure ZeroGPU latency, visitor identity or the accuracy
of automatic tool selection.

## Visitor quota and release

The hosted app requires ZeroGPU mode. It has no owner inference API key,
Modal route, payment automation or hardware upgrade. Nemotron requests
35 seconds at xlarge, which uses quota at twice the standard rate.
Lite requests 15 seconds at standard size. [Free quotas](https://huggingface.co/docs/hub/spaces-zerogpu)
and available hardware constrain service. Authenticated visitors are subject
to their own plan. On exhaustion the UI displays the error and preserves
the prompt for retry.

The embedded client follows [Gradio's handoff](https://github.com/gradio-app/gradio/pull/13210).
Only the Hugging Face parent origin and window may confirm support. Each
submission requests the current ticket over a private message port. Only
`X-ZeroGPU-Token` and `X-ZeroGPU-UUID` may pass from the parent to the
same-origin chat route, without redirects or storage. The proxy handles
the conversion to the runtime's identity header. Filtering for the
runtime header on the frontend dropped the Hub credentials in the first
attempt. No chat text goes through the messaging channel.
Timeouts and absent support fall back to anonymous access. The HTTP smoke
client uses [the Hub's separate CLI header](https://huggingface.co/docs/hub/spaces-agents)
only on explicit request. That check cannot verify the signed-in iframe.

Run the release commands from the project root with an already
authenticated Hub client. Review the allowlisted files from
`demo.publish.release`, including the model-specific card, and
verify the current Space head before publishing. The allowlist excludes
the publisher, tests, logs, Rust and Rattle sources and scheduler binary.
Set `EXECUTOR` to the reviewed Linux release library built above. The
[pinned SHA-256](space/device.py) must match after stripping the library.
Both Spaces install the same library and verify it before loading it.
The checked scheduler is installed through private Space configuration.
Verify its digest against the compiler verdict before changing the pin.
The installation command fills missing parts of this particular release.
A binary upgrade requires a separately reviewed rotation. Pass
`--binary` only with a reviewed empty Space and its exact revision.

Nemotron also requires the reviewed Linux x86-64 companion package. Set
`AGENT_BUNDLE` to its local path. The [release pins](space/artifacts.py)
cover the entire ZIP and each executable inside it. It contains only the
`rattle-space` Rust bridge, the checked `agent` turn controller and
third-party notices. The publisher rejects an unknown package before
modifying the Space. The runtime checks it again before installation.
The CLI, server, weights and credentials stay out of this package.
Lite has no agent dependency.

```sh
.venv/bin/python demo/publish.py --executor "$EXECUTOR" --model nemotron --agent-bundle "$AGENT_BUNDLE" --publish "$REVIEWED_SPACE_SHA"
.venv/bin/python demo/publish.py --executor "$EXECUTOR" --space PeaBrane/rattle-sgl-lite --model qwen --publish "$REVIEWED_LITE_SHA"
.venv/bin/python demo/smoke.py --hf nemotron
.venv/bin/python demo/smoke.py --hf auto
.venv/bin/python demo/smoke.py --hf web_search
.venv/bin/python demo/smoke.py --lite --hf all
```

Each hosted tool mode (`auto`, `web_search`, `read_result`,
`calculate`, `search_document`, `weather`, `local_time`) sends one request and
uses the caller's included GPU quota. Run these separately from offline CI.

## Validation on the public Space

The [shared harness release](https://huggingface.co/spaces/PeaBrane/rattle-sgl/commit/690422d3c40044044d69e97e18e7a396a4502c4e)
reached `RUNNING` on free ZeroGPU. All 17 release files and the served
HTML matched the reviewed package. Eight invalid requests returned the
expected 400 or 413 responses. The available visitor quota was below the
cost of one xlarge grant, so generation on this hosted revision and
signed-in browser quota attribution remain unverified. The
[A100 run](#real-model-replay-on-an-a100) used the same agent executables.

On 2026-12-26 PT, the full 52-layer checkpoint loaded on the free candidate
(`0f9624ae`) and canonical Space (`2311057e`). Both runs streamed
“marigold”, recalled it on turn two, rejected a competing prompt, stopped
a long reply and returned 43 for 17 + 26. Each final frame had zero active,
waiting, pinned and committed counts. This tests short chat. The Markdown
releases (`ce37fa73`, Lite `4994bdb7`) changed only HTML. The Hub iframe
and five deployed files matched the generated assets. A two-turn Lite
check reused 16 tokens. The HTTP client used its own free Hub quota.
Signed-in browser attribution remains unverified.

### Earlier Qwen release

At Space revision `ab552fb`, the deployed HTML matched its checkout.
Node exercised the actual message-channel code with simulated trusted
and untrusted parents, the observed Hub header pair, ticket rotation,
missing responses and aborts. The footer reports receipt of a ticket,
which is distinct from successful authorization by the upstream proxy.
The Hub page embedded the right host. No signed-in browser was controlled.

Seven invalid inputs were rejected. The hosted test recalled a word in a
second turn with 16 reused tokens, and the same reply appeared cold. A
second prompt fork reused 176 of 202 tokens and matched cold generation.
That tiny model answered the color question incorrectly in both cases.
Equality checks cache behavior only. A concurrent request received 429,
the wrong Stop ID was ignored and the real one cancelled before the cap.
Active, waiting, pinned and committed counts all returned to zero. A second
Stop was sent at admission, before the client read any token. Tokens can
still be in flight during the HTTP round trip. Retrying the same prompt in
the same session started cold. A 199-token prompt then finished at its
six-token output cap. Anonymous checks
on the preceding backend also verified generation and quota exhaustion.
