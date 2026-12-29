# Live chat

[Rattle Chat](https://huggingface.co/spaces/PeaBrane/rattle-sgl) runs NVIDIA
Nemotron 3 Nano 30B A3B BF16 at `bf77c3174f68ad409e1c2aa60daeb46e32d1c606`.
[Lite](https://huggingface.co/spaces/PeaBrane/rattle-sgl-lite) runs
Qwen3-0.6B BF16 at `c1899de289a04d12100db370d81485cdf75e47ca`.
Both use pinned safetensors, native Transformers, greedy decoding and
thinking disabled. Each Space serves one fixed model. Open the Hub page
for the visitor ticket handoff. The bare app uses the anonymous pool.

Assistant replies render a Markdown subset as text nodes and fixed DOM
elements. Bold, emphasis, headings, lists, tables, rules and code can
update while streaming. Model HTML and links stay inert. Only provider links
in the separate sources panel are clickable. History retains the original
text and user messages remain plain text.

## Optional tools on Nemotron

**Auto** starts selected. Try “What time is it in Tokyo, what’s the weather
there, and about how much is a 10 km taxi ride in USD?” The answer streams
below an expandable list of results and sources. Ordinary questions have
no tool panel. Choose **Off** for a single model pass without tool access.
Off survives New chat on the same page. Reloading restores Auto.

1. Nemotron sees the latest question and plans zero to four independent calls
   as a JSON array of string pairs. The Space buffers the plan through EOS.
2. Python validates the complete list, allowed names, shapes, inputs and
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

A malformed or truncated plan cannot start a lookup. The adapter restarts the
worker at most once in a 35-second grant with fresh model state. The private
socket carries the new prefill plan. Auto screens some common sensitive
patterns before web and city lookups. This filter can miss private information.
Never send secrets. Verify citations, city matches and estimates against the
separate results panel.

Provider requests have fixed HTTPS destinations, deadlines, cooldowns and
response limits. They use no credentials. Stop ends the wait and suppresses
the answer but cannot retract a query already sent. In-flight network threads
keep their provider slot until they finish. The parser, tool dispatch, retrieval
and two-step lifecycle are tested Python code outside the scheduler proof.

## Request and trust boundaries

The Gradio Server application accepts one active turn and rejects overlap
with HTTP 429. The body limit is 32 KiB (288 KiB for file search including
JSON escaping), the conversation limit is six turns and 4,096 characters,
and the token limits per model pass are 1,024 in and 128 out.
A visitor sends the whole conversation on each request. Random IDs are
in-memory capabilities for Stop and session continuity. Avoid sensitive
content. This public demo provides no user authentication or durable history.

The [checked Rattle scheduler](../notes/scheduler.md) from the original
serving release (SHA-256 prefix `89d67925`) issues a ticket, token chunk
and page IDs before each forward. The GPU worker streams output through
the Spaces SDK and receives plans over a private Unix socket. Only the
parent communicates with Rattle. Stop can win through the final device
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

The Engine panel shows a snapshot for this turn, including the latest
scheduler counts and cache reuse at admission. First text is timed in the
client from submit through visible text, including the visitor handoff and
GPU wait. The rate uses the server's emitted tokens after the first divided
by elapsed time between the first and latest emission. Neither measurement
is a comparison against another engine.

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
the publisher, tests, logs, server sources and binary. The checked
release is installed separately through private Space configuration.
Verify its digest against the compiler verdict before changing the pin.
The installation command fills missing parts of this particular release.
A binary upgrade requires a separately reviewed rotation. Pass
`--binary` only with a reviewed empty Space and its exact revision.

```sh
node --test demo/*.test.mjs
.venv/bin/python -m unittest discover -s demo -p 'test_*.py'
RATTLE_CHAT_TEST_BINARY="$BINARY" .venv/bin/python -m unittest demo.test_webtool
.venv/bin/python demo/publish.py --model nemotron --publish "$REVIEWED_SPACE_SHA"
.venv/bin/python demo/publish.py --space PeaBrane/rattle-sgl-lite --model qwen --publish "$REVIEWED_LITE_SHA"
.venv/bin/python demo/smoke.py --hf nemotron
.venv/bin/python demo/smoke.py --hf auto
.venv/bin/python demo/smoke.py --hf web_search
.venv/bin/python demo/smoke.py --lite --hf all
```

The scheduler test uses scripted model output and an injected provider.
Set `RATTLE_NEMOTRON_TEMPLATE` to the pinned Jinja template for an optional
rendering check with Jinja2. Each hosted tool mode (`auto`, `web_search`, `read_result`,
`calculate`, `search_document`, `weather`, `local_time`) sends one request and
uses the caller's included GPU quota. Run these separately from offline CI.

## Validation on the public Space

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
