# Online serving evidence

Start with the [token server](../docs/reactor.md). The same executable runs
[split serving](../docs/disagg.md), [HiCache](../docs/hicache.md),
[speculation](../docs/spec-native.md) and [rank coordination](../docs/tp_native.md)
as separate modes. Each [Rust frontend](../docs/native.md) can run a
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

## Reproduce the CPU checks

Use the [checked Linux build](../docs/build.md) and its sibling controllers.
Run from the repository root. Use a fresh output directory for each Modal run.

```sh
.venv/bin/python -B -m tests.spec_batch "$BINARY" "$CONTROLLERS/spec"
.venv/bin/python -B -m protocols.route.test_index "$CONTROLLERS/route"
.venv/bin/python -B -m tests.local_index "$BINARY" "$CONTROLLERS/route" --frontend "$FRONTEND"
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
