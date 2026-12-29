# Disaggregated prefill and decode

One [Rattle host](reactor.md) coordinates prefill and decode on two GPUs
on the same machine. In the lazy modes, decode owns the published GPU
prefix. Short warm appends can run on decode. Longer appends bring the
missing history to prefill and transfer new KV back to decode.

| Host mode | Worker topology | KV transfer and cache |
| --- | --- | --- |
| `--serve-pd` | One two-GPU executor | NIXL with on-demand reverse copies |
| `--serve-pd-eager` | One two-GPU executor | NIXL with eager reverse mirroring |
| [`--serve-split-peer`](#cross-process-peer-hicache) | Separate prefill and decode executors, one GPU each | Host-staged loopback TCP, a CPU cache per executor and optional peer imports |

The CPU checksum worker can exercise either topology. Recorded GPU
checks used BF16 Qwen3-0.6B on two L4s.

## Integrated host

For the single-executor mode, start the [device worker](device.md) first.
Pass the four ports from its `DEVICE` banner to the
[checked Linux host](build.md#local-build) in the printed order. Set
`MODEL=mock` for two independent checksum stores.

```sh
"$DEVICE" --mode pd --model "$MODEL"
"$BINARY" --serve-pd 9010 "$P" "$D" "$PD" "$DP"
```

The four links serve prefill on visible GPU 0, decode on visible GPU 1,
copies to GPU 1 and copies to GPU 0. Each can have one outstanding
batch. For real inference, build `DEVICE` with
[`--features nixl`](../native/transfer/README.md) and set `MODEL` to a
local BF16 Qwen3-0.6B checkpoint. A Rust adapter registers both GPU
pools with one UCX agent, coalesces adjacent physical slots and copies
all KV planes for each granted interval. One mutex orders transfers in
both directions. Independent forward lanes can issue during a copy.
The worker captures decode graphs before service.

Each lane returns `RDY3` and the same 16-byte worker incarnation.
Different identities fail startup before the HTTP listener opens.
Keep the links on trusted loopback. After a device fault, restart the
host and worker with fresh pools.

| Acknowledged operation | Next step in lazy split serving |
| --- | --- |
| Prompt chunk | Queue a copy of just the written slots to decode. Hold the prediction. |
| Forward copy | Commit the prompt span. Only the final chunk can emit the first token. |
| Decode step | Commit the prediction. Publish full pages with decode residency. A partial page stays private to the request. |
| On-demand reverse copy | Mark the pinned full history page resident on prefill so a later prompt chunk can read it. |

For a short append in lazy mode, the host can run the whole new suffix
of at most 16 tokens on decode if the warm prefix ends at a page boundary,
prefill has yet to start and no other request is admitted or waiting.
Under pressure or for a longer suffix, it first pulls any missing pinned
history pages from decode to prefill. Then it copies the newly computed
slots back to decode before publication. In eager mode, a decode step
that completes a page holds its prediction through the reverse copy.
With [`--adaptive-routing`](pressure.md) the host can also choose D→P→D
for a short, uncontended append if measured rates favor the split.
The split metrics count acknowledged forward tokens (`pd_tokens`), reverse
pages (`dp_pages`) and prompt suffixes run on decode (`local_prefills`).

The [shared scheduler decision](../src/schedule.rt) calls the checked
[handoff](../src/handoff.rt) and [residency](../src/residency.rt) rules.
One physical page number names the corresponding slots on both devices.
Each launched copy has a fresh ticket. A lazy pull also records the
allocation generation and keeps the table pinned until its matching
quiescent acknowledgement. Stop before dispatch can release the table
immediately. Stop in flight suppresses new output immediately and defers
retirement until the acknowledgement. A cancelled pull preserves the old
decode image. The residency trace composes cancellation, late completion
and retirement for one funded row under its table and isolation assumptions.

The Rust-dialect host supplies the operation identity, prompt and boundary,
walks the page tables and preserves disjoint private writes.
The protocol assumes ordered reliable links within one incarnation,
fair polling, terminating transfers and truthful device completion.
These assumptions, PyTorch, transport, the full table invariant and
whole-server liveness are outside the transition proofs.

```sh
.venv/bin/python -m tests.pd_reactor --binary "$BINARY"
.venv/bin/python -m tests.pd_qwen --binary "$BINARY" --model mock --out results/mock.json
modal run tools/validate.py --mode split --binary "$BINARY" --out results/split
```

These commands exercise the eager host. The Modal hardware check runs
the [Python reference worker](../serving/pd_device.py) with pinned host
staging. For eager NIXL parity, use the
[Rust device check](device.md#reproduce-the-checks). The lazy policy
has a separate checksum test.

```sh
.venv/bin/python -B -m tests.pd_lazy --binary "$BINARY"
```

The [lazy test](../tests/pd_lazy.py) checks D→P→D, the short suffix under
decode pressure, Stop during a pull and recovery against eager and cold
checksum recomputation.

The [controlled test](../tests/pd_reactor.py) withholds each direction,
injects old replies and cancels both queued and issued copies.
The [trace test](../tests/pd_qwen.py) compares outputs against private
recomputation with the recorded forward batch shapes. CUDA events share
an origin only within each GPU. Overlapping event intervals can include
launch gaps. The trace alone cannot establish concurrent kernel residency
or a throughput advantage.

## Cross-process peer HiCache

The [frontend](local-index.md#peer-routing) routes to one token host for
the separate prefill (P) and decode (D) executors. Each owns a
512-page CPU arena, using 896 MiB of pinned host memory plus staging
with BF16 Qwen3-0.6B. One Rattle scheduler grants
the same logical page numbers in both GPU pools. Upgrade the host and
both workers together. The private handshake uses `SPKV0002` between
workers and a new lane magic starting at `0x53500201` on the host.

Start these processes in order in separate terminals. Use `MODEL=mock`
for a CPU run. For Qwen3-0.6B use a [GPU worker](device.md#qwen3-06b-on-linux)
and one immutable model directory. Decode prints four ports in order,
`D`, `TRANSFER`, `D_SPILL` and `D_RESTORE`. Only P connects to `TRANSFER`. The other
seven variables come from P's banner in order. The example accepts a
[donor](hicache.md#peer-kv-pulls) at token port 9011 with data port 9211.
Omit `--peer` to run without a donor.

```sh
CUDA_VISIBLE_DEVICES=1 "$DEVICE" --mode decode --model "$MODEL"
CUDA_VISIBLE_DEVICES=0 "$DEVICE" --mode prefill --model "$MODEL" \
    --decode-port "$TRANSFER" --peer-listen 127.0.0.1:9212 --peer 9011=127.0.0.1:9211
"$BINARY" --serve-split-peer 9012 "$P" "$PD" "$DP" "$SPILL" "$RESTORE" \
    "$IMPORT" "$EXPORT" "$D" "$D_SPILL" "$D_RESTORE" --route-epoch 1 --peer-domain 7
```

1. The router scores one contiguous local GPU plus CPU prefix, then one
   contiguous range from one donor. A gap stops the walk. The worker
   checks each full 16-token page against the exact token prefix. A new
   local hit wins over a donor hint. A failed fetch clears the hint.
   At least one prompt token remains for logits.
2. D restores its own CPU hits directly to GPU. At admission or after a
   D restore, an uncontended append of up to 16 tokens may run entirely
   on D. For a longer extension P pulls only the missing D-only pages.
   P can restore its own CPU images or import pages through its peer link.
3. Each P restore or compute span gets a fresh P→D ticket. The scheduler
   waits for D's matching receipt before committing the span. Stop prevents
   new output commits. Already queued frames can still reach the client
   before the cancellation event. In-flight work retains its pins until
   the matching quiescent receipt.
4. After publication the side completing a full page can spill it. Each
   side holds at most eight detached leases, including queued copies.
   A lease pins the published path through that page to keep its ancestors
   out of the eviction budget. It reserves no future pages. A full queue
   skips optional work. Drain and `/drop_gpu` account for both queues.
   The old spill and restore counters cover P. D counters use `decode_`.
   `spill_skips` counts capacity skips, excluding duplicate or private pages.

The donor and final D can differ. A split donor can export either CPU
arena through P. It releases the host read pin once the bytes have been
staged privately, with no reservation for a possible return. A detached
GPU-only donor page is ineligible for export. The receiving P/D pair is
fixed at admission and funds its own table through the handoff. Late
rebinding to a third decode worker would require another admission and
prefix check. The current scheduler does not perform that migration.

The [Rust link](../native/device/src/split/transfer.rs) carries exact KV
ranges through pinned host staging and ordered loopback TCP. Both copy
directions and D host exports share the link. Each frame is bounded to
64 MiB of payload. A peer may time out behind another transfer. A donor
export counts local staging and cannot establish successful remote use.
The two workers check layout and encoding, share a fresh incarnation and
echo the sequence, direction and exact ranges after the D-side fence.
The host waits for both sides. Losing the P/D link invalidates the pair.
Restart with fresh pools. The launcher must ensure identical weights,
configuration, KV semantics and a trusted network. The incarnation cannot
authenticate a worker or distinguish two same-shaped checkpoints.

The [checked planner](../src/schedule.rt) and [single-row trace](../src/handoff.rt)
cover the final P-side ticket, copy selection, late completion and
retirement on a funded span. They assume an accepted tier receipt,
no intervening table edits and truthful physical completion. The live
host still binds the row, span, prefix and residency to those decisions.
The wire, adapters, CUDA execution and progress of other requests remain
outside that proof.

The [tier gates](../src/tier_gate.rt) connect a matching D restore to
GPU residency and a completed writeback to the ledger refund. The host
supplies the exact prefix, table and arena. Private links assume ordered,
reliable frames. Progress requires fair polling and terminating copies.

Run the [split probe](../tests/split_peer.py) with the CPU mock
or append `--model "$MODEL"` for Qwen3-0.6B on two GPUs.
It checks token IDs, which spans run on each lane, Stop during a held
P→D acknowledgment, stale fallback and CPU recovery. In the GPU run
the donor shares P's GPU. A fresh receiver replaces that donor for
the final D-only host export check.
See the [Qwen3-0.6B results](../notes/protocols.md#peer-hicache-through-separate-prefill-and-decode-processes).

```sh
.venv/bin/python -B -m tests.split_peer "$BINARY" "$DEVICE"
```

## Single-process results

### Two-L4 comparison of lazy and eager copies

The [reuse driver](../notes/protocols.md#peer-and-split-reuse-checks)
ran Qwen3-0.6B BF16 at `c1899de` on two L4s with checked host
`cbffdf2d021d`, worker `20513521787d` and NIXL 1.3.2. The preflight
content check matched both planes including untouched slots. The runtime
warned that it could not scan PCI devices. This run used local UCX
with `self,sm,cuda_copy`.

The first three requests had identical prompt and generated token IDs
in both modes. The table counts logical token positions copied across
all KV planes, once per position per direction.

| Prompt / output tokens | Eager P→D | Eager D→P | Lazy P→D | Lazy D→P |
| --- | ---: | ---: | ---: | ---: |
| Seed 157 / 12 | 157 | 16 | 157 | 0 |
| Short append 169 / 8 | 9 | 16 | 0 | 0 |
| Long extension 329 / 8 | 153 | 16 | 153 | 32 |
| Total | 319 | 48 | 310 | 32 |

The short append ran entirely on decode. The next request pulled two
missing pages before prefill. In this one sequence, lazy mode copied
342 positions versus 367 with eager mirroring, a 6.8% reduction.
This measures work requested from the transfer lanes. Physical bytes,
overlap and latency benefits remain unmeasured.

All six exact ID comparisons passed, including cold recomputation of
the long extension. A separate cancellation case held a reverse copy
while two readers shared a prefix. The surviving reader retried with
a fresh ticket and matched the eager reference. All four processes
serving the model exited with zero outstanding reservations. See
`control/peer12/pdL4a/pd.json` for the ordered receipts.

### Two-L4 validation with the Rust NIXL worker

The following earlier comparison uses eager mirroring.

Use the same environment as the [device checks](device.md) with
`UCX_TLS=self,sm,cuda_copy` and two visible GPUs.

```sh
"$PYO3_PYTHON" -B -m tests.device_transfer --worker "$DEVICE"
"$PYO3_PYTHON" -B -m tests.device_parity --binary "$BINARY" --worker "$DEVICE" \
    --model "$MODEL" --mode pd --rounds 5 --replay-pd --report results/split-replay.json
```

The [contents probe](../tests/device_transfer.py) checks two planes with
2,048 bytes per slot after each transfer. A 128-token chunk followed by
29 tokens leaves a partial page. The probe writes a distinct value to
every slot in that page before returning it and checks a discontiguous
copy separately. Early attempts exposed two setup failures. UCX required
peer failure handling even for a self connection, then the real model
hit an invalid CUDA context on the reverse path. Both failed closed.
The [adapter setup](../native/transfer/README.md) describes the local
transport and context assumptions.

Using Qwen3-0.6B BF16 at `c1899de`, checked host `d6b72c12e05a` and
worker `d9ffa4ca32a1`, the one-round comparison passed with independent
schedules. Each arm served nine requests, including one cancellation,
and acknowledged 16 forward and eight reverse transfers. In the five-round
attempt, the two **Python controls** disagreed on token 11 of request 17
before the native arm started. Both outcomes are recorded in `moon9GpuH`.
The original runs did not capture their exact batch layouts.

The [batch replay](../tests/pd_replay.py) tests a narrower question.
During live native serving it records each complete reply before exposing
it to the scheduler. Two fresh Python workers then replay the exact same
requests in receipt order, including the physical page tables and batch
boundaries. Every reply byte must match, even for a cancelled request or
an intermediate prefill prediction. Concurrent independent operations are
serialized on replay. This assumes the scheduler orders conflicting grants.
It cannot show deterministic output across different schedules, transfer
overlap, or an independent numerical reference for the model.

In `moon9GpuI` the same binary and model passed the initial replay and a
five-round run. Across 33 requests the native worker completed 338 batches
(34 prefill, 246 decode, 34 forward copy and 24 reverse copy). Both fresh
references matched all 338 replies byte for byte. The transfers covered
40 forward and 24 reverse tickets. Five streams were cancelled, each
followed by successful recovery. The host finished with no active requests,
queued work, pins, commitments or in-flight tickets. The four-lane
capture also runs with checksum workers in [CI](build.md#continuous-integration).

### Sensitivity to batch layout

A [single-L4 diagnostic](../tests/batch_sensitivity.py) teacher-forced
request 17 through the same Qwen worker with transfers disabled. It kept
the prompt, preceding output and prefix builders fixed. Schedule A came
from the five-round native tape. B reconstructs a possible ordering from
earlier transfer tickets. The first ten greedy tokens agreed. Logits and
KV first differed after 54 input positions. At output 11, A chose token
25 and B chose 57960. Each schedule repeated exactly in A/B/B/A order.
BF16 Transformers eager attention on the full prefix preferred 25 by
0.125 logit over 57960.

Batch layout alone can reproduce the split. This leaves the original
cause open because B was inferred. Use `--diagnose-pd` with
[device parity](../tests/device_parity.py) to capture two independent
reference schedules and replay each against a fresh worker. Preserve
failed comparisons separately from fixed-schedule replay.

### Two-L4 validation with the Python reference worker

The checked [host build](../notes/scheduler.md#validation-record) ran
11 requests with Qwen3-0.6B in `splitLive2`. All published tokens matched
single-GPU replay using an independent KV allocation per request.
The warm prompt reused 144 tokens. The continuation reused 160, including
a page completed on the decode GPU. The final recovery reused 160.

The test withheld the first decode reply for request 10. After Stop the
stream terminated with one token, while 11 physical pages stayed pinned
and the host still accounted for 19 committed pages. Releasing the late
reply allowed retirement. The run ended with zero active or queued
requests, outstanding tickets, pins and commitments.

The trace recorded 27 prefill batches, 115 decode batches, 27 forward
copies and 11 reverse copies. On GPU 1, 18 forward H2D intervals intersected
decode intervals. The longest intersection lasted 1.88 ms. The controlled
CPU test also checked that two ready prefill replies can feed one copy
batch. A split lane polls at most eight replies per turn, so an incomplete
batch or stale traffic cannot monopolize the loop.

After adding the shared worker identity check, `comboSplit2` repeated
the two-L4 test with the [combined host](../notes/scheduler.md#validation-record).
All 11 requests matched replay, with 464 reused tokens and no pins,
commitments or pending replies at shutdown. The CPU suite separately
connected the final lane to a different worker identity and required
startup to fail before listening.

`modesSplit6` repeated the two-L4 run with reservations charged against
the actual page references. All 11 requests matched private-KV replay,
with one Stop, up to three rows per batch, 464 reused tokens and zero
outstanding work at drain. This replay checks equivalence to the same
model implementation with the observed batch shapes.

See the [standalone protocol](../protocols/pd/) for isolated transition
checks and the [archived Python worker](https://github.com/PeaBrane/rattle-sgl/blob/d48929c69fb98c3bea5c328ccdfd61cf4f8d0abf/docs/disagg.md)
for the earlier single-request experiment.

The design follows [SGLang's pending-token accounting](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/mem_cache/decode_prealloc.py#L43-L46)
and [decode release fences](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/disaggregation/decode.py#L2195-L2222).
[Dynamo's handoff handling](https://github.com/ai-dynamo/dynamo/blob/cd28951461be19b7e391188499ccd7318649d023/lib/router/host/src/prefill_router/handoff.rs#L317-L402)
distinguishes setup from successful delivery. [AISimulate's replay transitions](https://github.com/ai-dynamo/aisim/blob/949b38b8f17999ed6500f7d28f9a3559e76ec530/crates/core/src/replay/disagg.rs#L68-L96)
informed the separate source, destination and activation checks.
