# Online serving evidence

The first five standalone controllers below use Python drivers for I/O,
GPU work and completion reporting. The [native token host](../docs/reactor.md)
now integrates [split serving](../docs/disagg.md), [HiCache](../docs/hicache.md),
[speculation](../docs/spec-native.md) and [rank coordination](../docs/tp_native.md)
as separate modes. Each native frontend can run its own [local Rattle
index](../docs/local-index.md). See the linked checks for each implementation.
All contracts assume truthful reports about the original request and allocation.
The [hybrid and sparse guards](../docs/blocks.md) are separate architecture
fixtures.

## What the checks establish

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

## Hardware and interoperability

For real weights we used Qwen3-0.6B revision
`c1899de289a04d12100db370d81485cdf75e47ca`, BF16 and 16-token pages
on NVIDIA L4. Each configuration ran separately.

* [Split execution](../docs/disagg.md) matched monolithic results on
  two GPUs. Fork and append reused 16 and 32 tokens respectively. A
  cancelled handoff had a pending transfer. Thirty stale callbacks were
  rejected and reissue recovered. Both devices were in one process.
* [HiCache](../docs/hicache.md) restored 32 tokens after dropping GPU
  residency and poisoning storage. All 607,744 compared logit values
  matched exactly. Tests cancelled both transfer directions and injected
  partial failures. The HTTP owner drains copies between plans. Compute
  and transfer overlap in serving remains unmeasured.
* [Speculation](../docs/speculative.md) produced the same 18 greedy IDs
  in four verification rounds on a repetitive weekday prompt. Forced
  acceptance lengths 0, 2 and 4, output caps, EOS and stale completion
  exercised rollback. These observations cover n-gram proposals only.
* Each of the three workers served the same 18-token fixture through JSON,
  SSE and the former private token interface. Busy admission, DELETE, dropped
  connections and cold regeneration were checked. After retirement there
  were zero active requests, waiters, pinned pages and outstanding credits.
* [Mini-Dynamo](../docs/routing.md) ran two Qwen processes on one L4
  with two independent frontend indexes. A 42-token prompt hit 32 GPU
  tokens on the non-sticky worker. After eviction it recovered two host
  pages. A stale GPU hint caused zero hits and zero restores after a full
  flush. Reconciliation returned traffic to the sticky worker. All four
  responses matched the direct four-token continuation.
* The [Rust worker](../docs/dynamo.md) registered with the stock Dynamo
  1.8.0 frontend. On one L4, Qwen3-0.6B produced the same eight-token
  completion via the direct host, JSON and SSE. The frontend recorded a
  store, and both repeats hit 16 tokens. A controlled worker exercised
  consumer-side removal, disconnect with a pinned batch and recovery.
  Separate two-L4 regressions after removing the bridge covered the
  standalone PD, HiCache, speculative and tier-routing adapters.
* Dynamo 1.8.0 served completion and chat requests through its own frontend
  and the former Python backend at `29430bb`. The real Qwen check
  saw three accepted store events, 32 worker hit tokens, a two-row batch
  and recovery from a cancelled stream. The standalone indexer also
  passed eviction, lost flush, reconnect and restart with a mock executor.
  Single-worker results establish ingestion, leaving multi-worker Dynamo
  routing preference unmeasured.
* [OpenAI Agents SDK](../docs/agents.md) ran two turns with one deterministic
  fixture lookup in JSON and streaming modes, with and without speculation.
  All four runs consumed the matching tool result. Scripted cases test
  malformed output, parallel calls and cancellation. The server never
  executes tools. The parser runs after generation with a limited schema
  subset and can reject a response.
* [Two-rank hybrid](../docs/ranks.md) used seed 20261226 and the five-block
  synthetic Nemotron slice described in the [kernel report](../docs/hybrid-lab.md).
  Both L4 ranks observed 27 reductions and five gathers, five commits and
  two cold aborts. A width mismatch and missing gather outputs fenced
  invalid launches. This leaves warm checkpoint rollback and full-depth
  inference untested.

These are correctness workloads. See [matched measurements](measurements.md)
for the separate timing experiment and its limitations.

## Historical Python Dynamo integration across worker modes

At `29430bb`, the same released Dynamo 1.8.0 frontend and custom backend
served real Qwen3-0.6B in all four configurations. Each ran in a separate
temporary app with one worker registration, a KV-aware frontend,
the native ZeroMQ subscriber and 256 device pages. The split worker used
two L4s behind that one registration. The other runs used one L4 each.
The adapter and its dedicated test harnesses have since been retired.

| Mode | Prompt tokens reused | Accepted store events | Additional observation |
| --- | ---: | ---: | --- |
| Batch | 32 | 3 | Two concurrent requests in one forward |
| Split | 32 | 1 | Busy rejection while the split worker streamed |
| HiCache | 32 | 3 | Seven host pages retained after clearing the GPU, one restored for the retry |
| Speculation | 32 | 3 | Sixteen draft tokens proposed across ten verification rounds in the completion comparison |

The hit counts are increases in the worker counter across the JSON and
streamed repeats of one primed prompt. The store counts come from the
sidecar's cumulative native acceptance counter. They depend on polling
timing and do not establish that every clear or restore reached Dynamo.
The two counts describe different parts of the system.

Both completion and multi-turn chat produced identical text across modes
with an eight-token output cap. These short comparisons check transport and
generation consistency. The chat sample stops during reasoning.
All four runs cancelled a disconnected stream, drained outstanding work
and reproduced the direct completion. Each single-slot worker refused a
second direct request with 429 while busy. Its idle-only pin gauge cannot
report live load.

Each of `dy3batch/`, `dy3pd/`, `dy3hicache/` and `dy3spec/` contains
`inputs.json`, `devices.csv`, `run.log` and `receipt.json`. The CPU
regressions are in `cpu6.log`, `dykv3.log`, `kv3.log` and `route5.log`.
`tier2/tier_routing.json` reproduced the earlier two-frontend result
byte for byte. The current [observation fixtures](../tests/kv_observation.py)
cover cancellation before physical drain and a disconnected flush.

## Evidence record

### Scope audit, December 26, 2026 PT

At `97f77c0`, separate static reviews of the demo, protocols and
measurements were cross-checked against the code and saved logs. The
verdicts below apply to those runs. The worklog records the follow-up
changes and the new executable separately.

| Claim | Verdict and evidence |
| --- | --- |
| Former Python Dynamo backend | Tested in the four recorded modes in `dy3{pd,hicache,spec,batch}`. These receipts predate retirement and are not evidence for the Rust frontend. A stock SGLang gRPC sidecar remains unverified. |
| Tool integration | The SDK made a **required named call** and consumed its result in four runs. It had no choice among tools. Those runs establish neither general tool selection nor a rejected draft inside the call. See [agents](../docs/agents.md). |
| Hybrid ranks | `hybrid1` and `ranks3` exercise the [five-block synthetic fixture](../docs/hybrid-lab.md). The full public checkpoint uses native Transformers on a separate single device. |
| Cache and cancellation | Ticket fencing assumes truthful completion and distinct request attempts. The [HTTP attempt header](../docs/http.md) fences delayed deletes for callers reusing IDs. The former Python backend required a Dynamo context ID to stay unique through its callbacks. |
| Performance | [Earlier HTTP controls failed](measurements.md#evidence-audit-2026-12-26-pt). No speed claim transfers to the new loop or the public chat. |

The earlier demo could accept Stop during final export and still report
success. The [lifecycle tests](../demo/test_lifecycle.py) now cover the
race, scheduler timeout and cold hybrid start. The [release tests](../demo/test_publish.py)
require a reviewed head before secret installation. Hosted CLI success
still leaves embedded browser quota attribution open.

### Prior receipts

Controller sources are in `40269e5` and execution adapters in `c59ea8e`.
The following private paths are relative to the campaign artifact root.
The vault worklog is `2026/December/26/rattle-sgl-20261226-worklog.md`.

| Check | Evidence |
| --- | --- |
| Build and mutation controls | `base2/inputs.json`, `multi2/protocols.sha256`, `moon-{pd,spec,ranks}/summary.json`, `moon-hicache/evidence.json`, `moon-route/verified.json` |
| Scheduler, routing and indexer | `cpu5.log`, `route4.log`, `kv2.log`, `tier1/tier_routing.json` |
| GPU execution and HTTP | `pd3/disagg.json`, `hicache3.log`, `spec3.log`, each run's `worker_*.json` |
| Distributed execution | `ranks3/ranks-{0,1}.json` |
| External integrations | `dykv2.log`, `dygpu2/run.log`, `sdk3/client.jsonl`, `sdk3spec/client.jsonl` |

The first real single-tool run failed with a missing required call. Supplying
only the opening syntax changed that prompt. The reported results are for
the revised prompt. A subsequent parser regression rejects reasoning
markup inside the forced name. Success here measures one task and client
configuration, with no estimate of general tool-use reliability.

## Reproduction

Use the [checked build](../docs/build.md) with compiler revision
`3237c1496bb7566637d2bacf51c67d8c984d4e56`. The first 16 hex digits of
the measured SHA-256 digests are below. Each executable matched its
corresponding verdict byte for byte.

| Scheduler | Handoff | HiCache | Speculation | Routing | Ranks |
| --- | --- | --- | --- | --- | --- |
| `89d679250cc4eae0` | `7a904b16d5c484f6` | `1e7361ecef62905d` | `b43bcaa213d1da59` | `2dd7489538c77cab` | `bbc0615def95cde6` |

Set `BINARY` to the checked scheduler and `CONTROLLERS` to the directory
of protocol builds. Use fresh destinations and retain console logs beside
the input manifests. GPU checks run on remote hardware and incur usage.

```sh
for mode in pd hicache spec route ranks
do
  modal run tools/validate.py --binary "$BINARY" --mode "$mode" \
    --controller "$CONTROLLERS/$mode" --out "results/$mode" || exit 1
done
modal run tools/validate.py --binary "$BINARY" --mode tier \
  --controller "$CONTROLLERS/hicache" --index "$CONTROLLERS/route" --out results/tier
modal run tools/agent_test.py --binary "$BINARY" --out results/sdk
modal run tools/agent_test.py --binary "$BINARY" --spec "$CONTROLLERS/spec" --out results/sdk-spec
```
