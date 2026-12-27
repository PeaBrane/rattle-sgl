# Live chat

[Open the Space inside Hugging Face](https://huggingface.co/spaces/PeaBrane/rattle-sgl)
to use a signed-in visitor's ZeroGPU quota. The bare app URL runs outside
the Hub iframe and uses the anonymous pool. The Space runs real BF16
Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca`.
It accepts plain text and generates greedy replies with thinking disabled.
The public product has no model selector, tools, benchmark or paid fallback.

## Request and trust boundaries

The Gradio Server application accepts one active turn and rejects overlap
with HTTP 429. The body limit is 32 KiB, the conversation limit is six
turns and 4,096 characters, and the token limits are 1,024 in and 128 out.
A visitor sends the whole conversation on each request. Random IDs are
in-memory capabilities for Stop and session continuity. Avoid sensitive
content. This public demo provides no user authentication or durable history.

The [same checked Rattle scheduler](../notes/scheduler.md) that owns
continuous batching in the private server runs here with a batch limit of
one. It issues a ticket, a token chunk and page IDs before each forward.
The Python worker calls Transformers SDPA on a temporary logical KV view
within a ZeroGPU allocation. The pinned Spaces SDK streams output one way,
so a private Unix socket carries subsequent plans back to the GPU worker.
Only the parent communicates with Rattle. Successful turns scatter the new
KV into 80 host pages of 16 tokens each. The parent waits for export before
another admission. A new grant gathers the exact authorized prefix.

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
Modal route, payment automation or hardware upgrade. It asks for a 15-second
grant. [Free quotas](https://huggingface.co/docs/hub/spaces-zerogpu)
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

Run the release commands from the private project root with an already
authenticated Hub client. Review all five files in `demo/space` and
verify the current Space head before publishing. The allowlist excludes
the publisher, tests, logs, private server sources and binary. The checked
release is installed separately through private Space configuration.
Verify its digest against the compiler verdict before changing the pin.
The installation command fills missing parts of this particular release.
A binary upgrade requires a separately reviewed rotation.

```sh
.venv/bin/python demo/publish.py --binary "$CHECKED_BINARY"
.venv/bin/python demo/publish.py --publish "$REVIEWED_SPACE_SHA"
node --test demo/quota.test.mjs
.venv/bin/python -m unittest demo.test_lifecycle
.venv/bin/python demo/smoke.py limits
.venv/bin/python demo/smoke.py --hf all
```

## Validation on the public Space

At Space revision `ab552fb`, the deployed HTML matched this checkout.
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
