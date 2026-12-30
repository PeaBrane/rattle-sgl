# Online serving evidence

Start with the [token server](../docs/reactor.md). The same executable runs
[split serving](../docs/disagg.md), [HiCache](../docs/hicache.md),
[speculation](../docs/spec-native.md) and [rank coordination](../docs/tp_native.md)
with distinct worker contracts. The [combined mode](../docs/disagg.md#cross-process-peer-hicache)
supports peer pulls during split serving. Each [Rust frontend](../docs/native.md) can run a
[local Rattle index](../docs/local-index.md). Each mode has its own
worker contract and integration tests.

## Agent turns

The [companion](../native/agent/README.md) uses a separate
[turn controller](../protocols/agent/src/turn.rt). The
[CPU replay](../protocols/agent/test_turn.py) includes three calls, two
steers, Stop, duplicate results, late publication and a fresh turn.
The checked transition chooses the next action. It rejects stale
generations, first-plan replays during the second plan and duplicate
slot completion. Only the last owed receipt in the first batch can
trigger a second plan, and only under a two-round budget. The controller
preserves that budget when a correction replaces an attempt. Once Stop
is accepted, only the local drain can advance the turn, to a terminal state.

The controller distinguishes reasoning, its end and answer text. A close
or the first answer delta seals reasoning. Every subsequent transition in
that epoch preserves the seal, including Stop and drain. The
[negative control](../tools/build_protocols.sh) allows late reasoning
and must fail the reasoning contract. These checks depend on adapters
classifying the model output correctly.

These are contracts on individual transitions. Rust owns process isolation,
provider parsing, matching each result to its invocation and executing
each grant once. The adapter drops the old stream or tool future before
reporting a drain. The inference server must still retire its own GPU work.

## Isolated protocol checks

The standalone controllers below have independent Python drivers and
oracles. Their results apply to each isolated decision. A proof on a
standalone controller does not cover its integration into the host.

| Controller | Checked boundary | Independent replay or fault test |
| --- | --- | --- |
| [Handoff](../protocols/pd/) | Versioned grant, cancellation and release after quiescence | 70,245 events per run, including retry and late acknowledgements |
| [HiCache](../protocols/hicache/) | Reader and transfer pins, generation checks and publication or rollback | 24,000 operations and 120,000 slot comparisons per run |
| [Speculation](../protocols/spec/) | Longest greedy agreement, correction or bonus, committed KV extent and ticket retirement | 2,730 token pairs and 720 event orderings |
| [Routing](../protocols/route/) | Version transitions, contiguous prefix credit, scoring and ties | 2,048 choices against an oracle with reordered, dropped and duplicated updates |
| [Ranks](../protocols/ranks/) | Leader decisions, versioned ordinal permits, drain and retirement | 180 reachable states and 249 valid transitions in the bounded exploration |

Eighteen deliberate changes across the five controllers failed their
intended proof checks. The restored programs passed. Independently, the
[scheduler regression](../docs/regressions.md) passed 432 bounded fork
histories and 256 generated histories beginning at seed zero.

The proof boundary excludes the wire parsers, map contents, physical
buffer identity, tokenization, GPU and network implementations. A timeout
cannot release a pin. Safety can require quarantining a failed slot.
Conditional progress needs fair service, an eventually delivered or retried
message, healthy participating ranks and terminating device work and
collectives. The rank protocol's bound counts state changes for one plan.
It gives no wall-clock bound or starvation guarantee for arbitrary arrivals.

## Serving integration

- [Split execution](../docs/disagg.md) and [HiCache](../docs/hicache.md)
  test delayed acknowledgements, cancellation and real Qwen KV movement.
  Each guide distinguishes work concurrently in flight from GPU overlap.
- [Speculative batches](../docs/spec-native.md) test correction, bonus
  tokens and cleanup before a page can reenter the cache.
- [Dynamo](../docs/dynamo.md) uses Rust for registration and [KV events](../docs/kv-events.md).
  [Local routing](../docs/local-index.md) is a separate choice. A hint
  never grants the right to read another request's KV pages.
- The [Agents SDK](../docs/agents.md) tests a real Qwen call and its result
  through the native frontend. Scripted turns check parser edge cases.
- [TP2](../docs/tp_native.md) and [architecture checks](../docs/blocks.md)
  use synthetic weights. A KV hit alone cannot resume a recurrent layer.
  General hybrid reuse needs the deepest compatible checkpoint on both
  ranks and replay from there. This remains open.

### Native Qwen verification and tier recovery

One L4 ran the checked host and the Python-free Rust worker with BF16
Qwen3-0.6B revision `c1899de2`. [The mode probe](../tests/native_modes.py)
compared completed generations to ordinary native compute. It then
checked cancellation while a worker reply was held. The two prompts
exercise repeated suffixes and counting.

* Speculation accepted 15 of 15 drafts on the first request and rejected
  13 of 18 on the counting request. Across these requests, Stop and
  recovery, 15 of 17 verification batches replayed CUDA graphs. The
  worker cleared 17 slots, accounting for 16 unaccepted drafts and one
  pending input on Stop. The host drained with no stale replies or pins.
* The tier worker spilled 19 pages and copied 10 pages back to the GPU.
  Stop suppressed one publication. The nine published restores and
  subsequent warm reuse produced the same IDs as the cold tier and
  compute runs.
* [Chat replay](../tests/runtime_gpu.py) matched Transformers BF16 eager
  and SDPA on 24 serial and 24 pipelined requests, using eight prompts
  three times per mode. The pipeline fenced all 189 submissions and
  reached two pending replies. These checks cover short greedy sequences.
  The [earlier stress mismatch](../docs/device.md#l4-results-and-limits)
  remains open.

The [CPU driver](../tests/native_abi/check.py) separately checks the
40-prediction replay after workspace growth, KV plane order, partial
copies and peer snapshots. The Linux CPU suites include split and lazy
PD. This run did not exercise multi-GPU NIXL or remote peer transfers on
hardware. The software counters give no throughput estimate.

To repeat, use the [native mode probe](../docs/device.md#python-free-qwen-worker)
and [chat command](../docs/device.md#reproduce-the-checks). The evidence is
in `proofA`, `linuxB` and `gpuA/{modes,chat}.json` under the campaign
artifact root. Host and worker SHA-256 prefixes are `d7f97fe0ffa4` and
`efae786e0228`. Private worklog
`2026/December/29/sgl-native-20261229-worklog.md`.

## Peer and split reuse checks

The [reuse driver](../tests/reuse_parity.py) compares exact token IDs
across fresh native processes. In peer mode, the receiver starts empty.
The test holds a successful import receipt during Stop, checks that no
image was published, retries and exercises a stale donor epoch. In split
mode, it records each transfer's direction, range, page table and ticket.
Two readers contend for a missing prefill image. The test cancels the
first reader and checks that the survivor gets a new ticket.

With the [checked host](../docs/build.md) and Rust executor, run each
case with `MODEL=mock` for CPU checks. To use Qwen3-0.6B, set `MODEL` to
the checkpoint directory and follow the [device setup](../docs/device.md).
Peer mode uses two processes on one GPU. Split mode requires two GPUs
and the NIXL build.

```sh
for mode in peer pd; do
    .venv/bin/python -B -m tests.reuse_parity --binary "$BINARY" --worker "$DEVICE" \
        --mode "$mode" --model "$MODEL" --report "reuse-$mode.json"
done
```

The checked Linux host `cbffdf2d021d`, router `acc06a49d194` and worker
`20513521787d` passed the CPU checks in `control/peer12/linuxB`.
All seven configurations drained to zero pins and outstanding reservations.
All ten token comparisons passed. The three new
[negative controls](../docs/build.md#replay-negative-controls) failed
at their expected proof goals. Restoring the source reproduced the host
verdict byte for byte. The host and router verdicts cover checked Rattle
functions. They rely on the caller, Rust transport and truthful completion
as described in the [scheduler notes](scheduler.md).

With real Qwen3-0.6B weights the same host and worker passed
[one-L4 peer reuse](../docs/hicache.md#one-l4-peer-validation) and
[two-L4 split reuse](../docs/disagg.md#two-l4-comparison-of-lazy-and-eager-copies).
The CPU frontend tests cover route selection. The GPU tests supply
the hint and verify cache use and output separately.

### Peer HiCache through separate prefill and decode processes

#### Independent prefill and decode CPU tiers

One [paired run](../tests/split_peer.py) on two NVIDIA L4s used BF16
Qwen3-0.6B at `c1899de289a04d12100db370d81485cdf75e47ca`, checked
Linux host `41f199d01bbe` and native worker `d427d7cdac28` (SHA-256
prefixes). P and D had different GPU UUID masks. Both devices showed
activity. The container reported a shared PID, so the device samples
alone cannot attribute work to individual processes.

All ten comparisons matched token for token. Seven compared the split
worker with the ordinary peer worker, and one repeated a warm prefix
after GPU eviction on the split worker. Those eight covered 68 output
IDs. The other two compared a cold prompt with its CPU repeat and a
fresh peer's eight-token reply with the cold reference after importing
one page completed on D. The probe supplied peer hints directly.

| Prompt | Reused GPU positions | Restored from D host | New prompt positions on P | D→P | P→D |
| --- | ---: | ---: | ---: | ---: | ---: |
| 21 tokens, short append on D | 0 | 16 | 0 | 0 | 0 |
| 65 tokens, mixed hit | 16 | 16 | 33 | 16 | 33 |

The short append computed five prompt positions on D. Across the full
trace, both workers counted 590 P→D and 48 D→P positions, or 67,665,920
and 5,505,024 bytes respectively. These counters exclude host exports.
D spilled four pages and restored two. Stop during a held P→D receipt
kept one pin and ten committed pages until the reply. Pins, commitments,
pending copies and stale replies all ended at zero.

The [CPU tests](../tests/peer_cache.py) additionally exercise distinct
split donor and receiver pairs, concurrent P and D spills, a cancelled
D restore and pressure. Holding the first spill reply let two successive
ten-page extensions reach the eight-lease bound in separate rounds.
Four optional spills were skipped. During the second round drain waited on 18 pinned
pages, including ten ancestors. The [new negative controls](../docs/build.md#replay-negative-controls)
rejected a mismatched spill identity, a terminal D restore and an
illegal short append. These checks cover specific decisions and traces.
They establish no general throughput, overlap or deadlock guarantee.

Evidence under `control/tiers14` includes `proofB`, `controlsA`,
`proofRouteA`, `linuxA/tiers.json`, `gpuA/unified.json` and `evidence.log`.
The controls preceded a private lane handshake version bump. All checked
module inputs were identical. The campaign log is at
`2026/December/26/rattle-sgl-20261226-worklog.md` in the private vault.

#### Earlier prefill-only CPU tier

The [original probe](https://github.com/PeaBrane/rattle-sgl/blob/a2e257399a4821af20b1b8a8e2cab77d709d4b1f/tests/split_peer.py) ran with the checked Linux
host `52ba99776f6c`, Rust executor `d91707875f48` and BF16 Qwen3-0.6B
at `c1899de289a04d12100db370d81485cdf75e47ca` on a two-L4 allocation.
The donor, prefill and decode executors ran in three processes. The
reference was the ordinary peer executor with the same weights. Its
cold run and CPU-restored repeat matched. Five completed requests on the
split replica matched all 44 reference token IDs. The test supplied the
peer hint and recorded the worker commands and replies.

| Case | Prompt positions run on P | Positions sent P→D | Positions sent D→P | Generated tokens |
| --- | ---: | ---: | ---: | ---: |
| Nine imported pages, 157-token prompt | 13 | 157 | 0 | 12 |
| Short append on D | 0 | 0 | 0 | 8 |
| Long append with two D-only pages | 33 | 33 | 32 | 8 |
| Stop with a held copy receipt | 0 | 16 | 0 | 0 |
| Stale donor epoch, one local CPU page | 136 | 152 | 0 | 8 |
| GPU prefix dropped, nine local CPU pages | 8 | 152 | 0 | 8 |

The two staging counters agreed on 58,490,880 bytes forward and
3,670,016 bytes back. Each position occupies 114,688 bytes across 28
layers, K and V, eight KV heads and 128 BF16 values per head.
The host counted 510 acknowledged P→D positions, including 16 that
reached D before the held acknowledgment. Stop discarded that span. The
request held one pin and ten committed pages until acknowledgment.
At drain, pins, commitments, pending copies and stale replies were zero.
A repeat with distinct GPU UUID masks for P and D reproduced every token,
span and byte count. The donor shared P's GPU. Device samples confirmed
activity on both GPUs. The container grouped the processes under one PID
in those samples, so per-worker attribution uses the launch masks and
the executors' own receipts.

This checks a serial workload with an instrumented transport. It
establishes neither a latency advantage nor general numerical parity.
The [launch instructions](../docs/disagg.md#cross-process-peer-hicache)
describe the transfer and proof boundaries. Evidence under
`control/unify13` includes `proofC` for two mutation rejections,
`replayA/split.json` for CPU checks and the `unifiedL4` and `placedL4`
directories for token IDs and byte receipts. A separate CPU stress run
in `replayA.log` checked 588 requests against full checksum recomputation.
It reached batches of eight and filled the 512-page CPU tier. The
[routing suite](../tests/peer_cache.py) also checks both directions
between split replicas, including an unavailable donor and a cancelled
import. CI runs the mock probes without allocating GPUs.

## Reproduce the CPU checks

Use the [checked Linux build](../docs/build.md) and its sibling controllers.
Run from the repository root. Use a fresh output directory for each Modal run.

```sh
.venv/bin/python -B -m tests.spec_batch "$BINARY" "$CONTROLLERS/spec"
.venv/bin/python -B -m protocols.route.test_index "$CONTROLLERS/route"
.venv/bin/python -B -m tests.local_index "$BINARY" "$CONTROLLERS/route" --frontend "$FRONTEND"
.venv/bin/python -B -m tests.peer_cache "$BINARY" "$DEVICE" "$CONTROLLERS/route" --frontend "$FRONTEND"
.venv/bin/python -B -m tests.pd_lazy --binary "$BINARY"
modal run tools/validate.py --mode cpu --seeds 1024 --binary "$BINARY" \
  --controller "$CONTROLLERS/spec" --delta "$CONTROLLERS/delta" --out results/cpu
modal run tools/validate.py --mode route --binary "$BINARY" \
  --controller "$CONTROLLERS/route" --frontend "$FRONTEND" --out results/route
```

The [archived results and commands](https://github.com/PeaBrane/rattle-sgl/blob/d48929c69fb98c3bea5c328ccdfd61cf4f8d0abf/notes/protocols.md)
cover the retired Python server, its named-tool harness, single-request
workers and two Qwen workers with skewed routing views. The present
CPU routing fixture uses controlled devices. Those older GPU results
remain evidence for the earlier implementation only.
