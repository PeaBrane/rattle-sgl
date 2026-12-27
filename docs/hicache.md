# Asynchronous GPU and CPU KV pages

## Integrated host

The [native host](../src/main.rt) uses the same HTTP registry, admission,
radix pool and cancellation path as the aggregate server. A [single GPU
worker](../serving/tier_device.py) exposes three private loopback ports
for compute, spill and restore, in that order. Start it on an isolated
Linux machine and pass its ports to a matching checked binary. Use
`--model mock` for checksum storage. The public chat runs separately.

```sh
.venv/bin/python -m serving.tier_device --model "$MODEL"
"$BINARY" --serve-hicache 9010 "$COMPUTE" "$SPILL" "$RESTORE"
```

The three lanes share a startup identity, as in [split serving](disagg.md).
Each lane can hold one batch of up to eight rows. A request can own one
issued operation at a time. Compute stops at the next 16-token page
boundary. A newly computed full page waits for its spill acknowledgement
before either the prediction or page becomes visible, unless an exact
CPU image already exists. An unrelated request can compute during a copy.
Restore requires one more prompt token beyond the full page so the last
logit can be recomputed. The 512 host slots give no admission credit
against the 256 device pages. Eviction selects an idle slot by ticket age.

Each CPU slot stores the complete token prefix within one immutable
model, layout and worker lifetime. Matching only the last page would let
two forks reuse incompatible KV. A retained child can be restored after
its parent was recomputed. Reuse assumes the same model semantics across
batch shapes. BF16 rounding may change the result near a logit tie.
The optional `--kv-events` view includes GPU-resident prefixes only.
Keep it private because it contains raw token IDs. An idle
`POST /drop_gpu` clears GPU metadata while preserving CPU images and
hit counters. Active or waiting requests return 409. The metrics endpoint
adds `cpu_cached`, `dma`, `spills` and `restores`.

The [checked lane decisions](../src/tier_gate.rt) reject stale or crossed
replies and suppress publication on cancellation. The [page transitions](../src/page.rt)
bind both copy endpoints to a ticket and allocation generations.
The [Rust-dialect coordinator](../src/tier.rt) constructs the views,
maintains the directory and applies those decisions. It remains trusted.
An issued copy retains its pins through cancellation until a matching,
quiescent reply arrives. On ambiguous failure, discard the entire
incarnation. Progress depends on fair dispatch, delivery and terminating
device work. No timeout authorizes page reuse.

```sh
modal run tools/validate.py --mode cpu --binary "$BINARY" --out results/cpu
modal run tools/validate.py --mode tier-native --binary "$BINARY" --out results/tier
```

### One-L4 validation

In `comboTier2`, the [Qwen3-0.6B test](../tests/tier_qwen.py) compared
13 requests against the same model implementation with private KV,
replaying observed compute shapes and input tokens. All emitted IDs
matched. The cold and restored prompts gave the same 12 tokens. The
server published 75 spills and 41 restores, leaving 75 CPU pages cached
and zero outstanding transfers, pins or reservations.

The test withheld one spill and one restore reply after synchronization.
Both requests stopped without delivering a token. Two page pins remained
while an unrelated request produced eight tokens. Releasing the replies
one at a time retired the pins without publishing either cancelled copy.
Before serving, a separate probe verified all 56 K/V planes and injected a
partial restore failure after one plane. The stream drained before return.

CUDA event intervals for compute overlapped 40 spill and 12 restore
intervals. These intervals include possible launch gaps. Establishing
hardware utilization or a throughput improvement requires a separate test.

`modesTier6` repeated the test with the [combined reservation
ledger](../notes/scheduler.md#validation-record). All 13 requests matched
replay, including the two Stops. The peer finished while two pins and two
copy tickets were held. The host again recorded 75 spills, 41 restores
and zero outstanding transfers, pins or commitments at drain.

## Serialized HTTP worker

The original [TieredQwen](../serving/hicache.py) path uses the scheduler
and a separate [page controller](../protocols/hicache/src/page.rt).
It remains available for direct comparisons.

[`Backend(cache)`](../serving/tier_backend.py) wraps one fresh `TieredQwen`.
Set `cache.driver.eos` when loading the model. Run the blocking
`generate(rid, prompt, limit, emit=emit, stopped=stopped)` on a dedicated
model thread. Only one request can own the worker. The HTTP service handles
admission and sends events back to its event loop.

The worker calls `emit(Event)` for committed tokens and one terminal event.
The length terminal includes the last token. An EOS terminal has reason
`stop` and omits the EOS token. Intermediate chunks stay private.
The worker checks `stopped()` before submitting, between steps and while
polling a transfer. It cannot interrupt a running model kernel. A committed
result can therefore arrive after the stop flag changes. For a cancelled
copy, the terminal event follows the DMA drain. A callback exception also
retires the request before propagating. A failed copy submission is drained
and raised as a worker error.

`stats()` returns a copy of the latest scheduler snapshot without touching
the scheduler pipe on the HTTP thread. The following counters use pages.

| Field | Meaning |
| --- | --- |
| `spills` | Successfully published device-to-host copies |
| `restores` | Successfully published host-to-device copies |
| `cpu_cached` | Currently retained pinned-memory images |
| `copy_cancellations` | Aborted copies drained after cancellation |
| `copy_failures` | Failed submissions drained before reporting an error |

The scheduler's `hits` counts GPU prefix tokens. CPU restores remain
separate. Run `Backend.flush()` on the worker thread while idle to evict
both tiers and reset the counters. It returns false if the slot is busy.
Eviction removes access to cached data and keeps the allocated arenas
available for reuse.

## Running the integration test

Use the GPU environment `lmsysorg/sglang:v0.5.6.post2`, a local BF16
Qwen3-0.6B checkpoint including its tokenizer, and matching checked Linux
executables for the scheduler and the controller. Run from the repository
root with Python assertions enabled.

```sh
python -m tests.hicache MODEL_DIR ./sgl ./hicache
```

The test first runs the scheduler and Qwen without tiering. It then caches
a different continuation of the same 32-token prefix, returns all eight
GPU slots to the scheduler, and fills their KV buffers with NaNs. A resumed
fork must restore two pages from pinned memory, produce the same four greedy
tokens and match every cold logit exactly. A subsequent GPU hit must match
again with no transfers. Matching only the second page under a different
first page must restore nothing. The test checks that single-row decode
actually captured a CUDA graph.

The race case gates both copy streams behind a delayed CUDA event. While
both directions are pending it attempts an early read, source eviction,
cancellation, duplicate cancellation, request ID reuse and another plan.
After the drain it attempts a stale acknowledgement and cancellation
against the same GPU slot in a later generation. A separate injection copies
one key tensor, then raises during submission in each direction. All these
paths use real device buffers. The injection models partial submission,
not a broken GPU. The JSON output includes measured stream intervals.
Overlap of start-to-finish intervals alone cannot establish simultaneous
PCIe transactions or an end-to-end speedup.

## Ownership and ordering

- Use a fresh scheduler with chunk size equal to page size and matching
  capacities in both controllers and Qwen. One owner calls `submit`,
  `step`, `poll` and `cancel`. Consume events returned from both `step`
  and `poll`. Drain pending transfers before planning again or closing.
- A page stores every layer's K and V. With 16 tokens, 28 layers, eight KV
  heads, head dimension 128 and BF16, each image occupies 1,835,008 bytes.
  The bounded pinned pool replaces the oldest idle image when full.
  The runner compares the entire token prefix, including parent pages,
  within a single immutable model instance.
- GPU hits follow the scheduler's radix lookup. On a GPU miss, a complete
  intermediate chunk can be satisfied by restoring its exact CPU image
  directly into the scheduler's issued page. The intermediate completion
  carries a placeholder result which the scheduler ignores. The last prompt
  chunk always runs through Qwen to get logits, even on a page boundary.
- The page controller gates source retention, destination reservation, reader
  pins, eviction and completion. Copy streams wait on the model stream for
  both previous writers and producers. The runner owns the host and device
  pools throughout. It publishes a destination only after the final event
  reports completion and the controller accepts the ticket. No layer can
  use a partly loaded page, including through CUDA graph replay.
- Cancellation holds the issued scheduler ticket until DMA drains. A
  submission exception synchronizes the affected stream before cancelling
  the row and records `last_error`. Failed or cancelled destinations stay
  unpublished. If synchronization, event recording, polling, a model call
  or control transport fails, discard the worker. Never recycle the pools
  on uncertain completion.
- `flush_gpu()` requires an idle scheduler. It returns the fixed GPU arena's
  slots for reuse and preserves the CPU images. It does not release the
  underlying CUDA allocation to the system.

## Scope and upstream design

The runner overlaps independent restores and compute within a plan and
uses separate load and spill streams. It waits for that plan's copies before
the next plan. There is no layer-by-layer consumption, distributed KV pool,
process recovery or recurrent checkpoint format here. The executable Rattle
guards concern page transitions. Python owns scheduling calls, image identity,
pin pairing and truthful event observation. CUDA, pinned storage, Qwen kernels,
the pipe and model immutability are trusted boundaries.

The producer fences, retained buffers and exception drain follow
[SGLang's transfer engine](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/mem_cache/l2_transfer.py#L164-L305).
The explicit acknowledgement boundary follows
[its load and write queues](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/managers/cache_controller.py#L1188-L1223).
This implementation polls one event per page and retains the scheduler's
write reservation until acknowledgement.
