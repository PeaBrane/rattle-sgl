# Two-GPU Qwen prefill and decode

[Split](../serving/disagg.py) runs one request at a time on a single host.
One Qwen3-0.6B executor computes prompt chunks and samples the first greedy
token. A second executor on another GPU consumes that token and generates
the rest. Each GPU has its own BF16 weights, CUDA stream, paged FlashInfer
cache and decode graphs. The [scheduler](../src/main.rt) owns the common
page numbers. The [handoff protocol](../protocols/pd/src/handoff.rt)
controls when the second executor can start and when each lease ends.

## Streaming from a serving thread

Use one serialized owner for the scheduler, protocol and both workers.
Pass a thread-safe event sink and a persistent stop flag to the owner.

```python
ids = split.generate(rid, prompt, limit, emit=events.put_nowait, stopped=stop.is_set)
```

Both callbacks run on the owner thread. They must return promptly without
raising, re-entering the slot or accessing either controller. An adapter
using an asyncio queue should post back to its event loop with
`loop.call_soon_threadsafe`. A disconnect sets the flag. The owner retains
the request until `generate` finishes, even if the client has gone away.

Each delivered [Event](../serving/driver.py) comes from scheduler completion.
Intermediate prefill predictions stay private. A length-limited last token
and its terminal flag arrive together. EOS and cancellation carry no token.
On cancellation, already delivered tokens stand, the final event has
`reason="cancelled"`, and `generate` returns `None`. A completed generation
returns the committed token IDs. Both callbacks are optional.

## Reproduce the GPU check

Use two matching CUDA GPUs, the `lmsysorg/sglang:v0.5.6.post2` image,
a local Qwen/Qwen3-0.6B snapshot at
`c1899de289a04d12100db370d81485cdf75e47ca`, the [checked scheduler](build.md)
as `./sgl` and the separately built [handoff executable](../protocols/pd/)
as `./pd`. Run from the repository root.

```bash
mkdir -p results
python -m tests.disagg "$MODEL_DIR" ./sgl ./pd
```

[The test](../tests/disagg.py) adds a third, monolithic executor on GPU 0.
It runs every scheduler row independently and requires equal greedy IDs,
including intermediate chunk predictions. Before the first forward on each
worker, any reused prefix must match that executor bit for bit across all
28 layers of K and V. This checks transfer and reuse against the same model
and row schedule. [The separate logits check](../tests/gpu_correctness.py)
compares the model implementation with Transformers.

The command prints JSON and writes `results/disagg.json` on success when
the directory exists. It fails if fewer than two GPUs are visible. Workloads
use 48 pages of 16 tokens, a chunk size of 32 and a seven-token limit.

| Case | Required observation |
| --- | --- |
| Cold | Prompt of 29 tokens crosses a page boundary during decode. |
| Fork | A different continuation hits the first 16 tokens. |
| Append | A 32-token hit includes three positions written on GPU 1. |
| Cancel | The H2D start fence has completed and its end fence is still pending when the slot acknowledges cancellation. No output escapes. |
| Reissue | The same request ID reuses both cancelled tail pages with a new suffix and a 512-token prefix hit. |

The streaming cases stop before forward, during prefill, during transfer,
after copy but before install, immediately after install, after a decode
forward and after its token commits. They check the event sequence, drain
phases and resource counts, then reuse the slot for a multi-chunk prompt.
The last two stop points execute one decode forward each. Only the latter
may expose that forward's token.

At each new handoff after the first, the probe replays the previous
generation's copy acknowledgement, install and decode completion. All 30
messages across both groups must leave the new slot unchanged, without a grant or a release.
A cancelled transfer that finishes too soon to observe the race fails the
check. Both devices synchronize and the scheduler must return the entire
pool after a flush.

## Ownership and ordering

1. Use a fresh batch-one scheduler, one handoff slot and two workers with
   the same checkpoint and page geometry. The final prefill ticket is the
   generation. A request ID alone never identifies a transfer. A terminal
   prefill result needs no decode lease.
2. `BEGIN` reserves the transfer. The source stream gathers initialized
   positions in logical order. One asynchronous copy writes pinned host
   memory. The destination stream waits on its CUDA event before submitting
   the copy from host memory. Only the computed prompt crosses this boundary.
   The sampled token is still the next decode input.
3. The destination scatters into scheduler-owned slots while private.
   Both streams drain before `COPIED`. Only `INSTALL` with a matching key
   and grant authorizes decode. The scheduler retains its own pins after
   the source transfer lease ends.
4. A cancellation at the transfer hook moves the slot into `DRAIN_COPY`
   and marks the outstanding scheduler row cancelled. It skips the scatter,
   drains both streams, acknowledges the copy, checks both releases and
   completes the cancelled row. Previously acknowledged chunks remain
   reusable. The final cancelled chunk stays unpublished.
5. When a decode step completes a page, copy that full page back before
   acknowledging the row to the scheduler. Otherwise the next prompt could
   find a published prefix whose final slots exist only on GPU 1. After the
   last decode write drains, accept `DONE` and the destination release
   before letting scheduler completion retire the request.
6. Poll for a stop before and after each forward and at handoff boundaries.
   An issued scheduler ticket keeps pages pinned. A stop in `READY`
   releases both transfer leases without a grant. A stop after install
   enters `DRAIN_DECODE`, synchronizes the decoder, then requires `DONE`.
   Only after retirement does the scheduler complete the cancelled ticket.
   This also handles a stop between tokens without scheduling another GPU
   forward. A stop racing a commit takes effect at the next observed boundary.

The design follows [SGLang's pending-token accounting](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/mem_cache/decode_prealloc.py#L43-L46)
and [decode release fences](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/disaggregation/decode.py#L2195-L2222).
[Dynamo's handoff handling](https://github.com/ai-dynamo/dynamo/blob/cd28951461be19b7e391188499ccd7318649d023/lib/router/host/src/prefill_router/handoff.rs#L317-L402)
distinguishes setup from successful delivery. [AISimulate's replay transitions](https://github.com/ai-dynamo/aisim/blob/949b38b8f17999ed6500f7d28f9a3559e76ec530/crates/core/src/replay/disagg.rs#L68-L96)
informed the separate source, destination and activation checks.

## Scope

The protocol relies on truthful quiescence acknowledgements and a single
owner with fresh, nonwrapping tickets. Python handles the pipes, device
selection, copies and validation. CUDA and FlashInfer execute the model.
The Rattle transition contracts do not prove these components. A pipe,
kernel or copy error stops the slot. Discard the failed session and
quarantine its resources until device teardown or confirmed drain.
Stops are cooperative. In-flight GPU work can delay the terminal event.
The split worker leaves HTTP to its caller and does not implement remote
transport, automatic retry or concurrent request overlap. The test makes
no speedup claim.
