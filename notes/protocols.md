# Online serving evidence

Start with the [token server](../docs/reactor.md). The same executable runs
[split serving](../docs/disagg.md), [HiCache](../docs/hicache.md),
[speculation](../docs/spec-native.md) and [rank coordination](../docs/tp_native.md)
with distinct worker contracts. The [combined mode](../docs/disagg.md#cross-process-peer-hicache)
supports peer pulls during split serving. Each [Rust frontend](../docs/native.md) can run a
[local Rattle index](../docs/local-index.md). Each mode has its own
worker contract and integration tests.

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

The [combined probe](../tests/split_peer.py) ran with the checked Linux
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
