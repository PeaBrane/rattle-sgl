# Asynchronous HiCache page ownership

This standalone controller tracks immutable GPU and CPU page images while a
single runtime issues asynchronous copies. It allows transfers on disjoint
slots to finish in either order. Each transfer covers one whole page,
including all participating layers. Run one controller per pair of pools.

| Page mode | Key | Ticket | Allowed access |
| --- | --- | --- | --- |
| Free | 0 | 0 | Reserve a destination or seed a completed GPU page |
| Ready | Positive | 0 | Read, copy out, or evict with zero readers |
| Outgoing | Positive | Positive | Continue reading the immutable source |
| Incoming | 0 | Positive | Exclusive DMA writes, no reads or reuse |

## Runtime contract

Use [HiCache](adapter.py) with `HiCache(binary, gpu_pages, cpu_pages)` as a
context manager. Slots are zero-based within each tier. The private pipe has
one owner and assumes valid framing, numeric ranges and indices.

1. Assign a nonzero u64 key to a completed immutable image. Maintain the exact
   prefix, model and layout identity outside this controller. Call
   `seed(gpu, key)` on a free slot only after its producer has finished.
   Pair every successful `pin(gpu, key)` with exactly one
   `release(gpu, key)` after the last consumer finishes. Reader counts are
   shared, so duplicate releases by one consumer can affect another.
2. Call `offload(gpu, cpu, key)` or `restore(cpu, gpu, key)` before queuing
   any writes. Zero refuses the copy. A positive ticket pins both endpoints
   and advances the destination generation. Order the transfer after the
   source producer and retain all buffers through completion.
3. Record an event covering every write. After quiescence, call
   `complete(ticket, ok)` with the outcome. A true return accepts the
   acknowledgement. Only an accepted success publishes the destination.
   Cancellation and partial submission require draining the stream before
   reporting failure. If quiescence cannot be established, quarantine the
   buffers and stop the worker. A timeout cannot release pins.
4. A failed transfer frees its destination while preserving the source.
   Retry with a fresh ticket. After successful offload, reclaim GPU capacity
   explicitly via `evict("gpu", gpu, key)`. Use `state(tier, page)` for
   observations. Tickets are scoped to one controller lifetime. Drain or
   quarantine old pools before restart.

## Proof and test boundaries

[The Rattle module](src/page.rt) implements the actual mutations. Its total
contracts cover initialization, seeding, exact reader increments and
decrements, idle eviction, paired reservation, fresh tickets, generation
fences on both endpoints, failure rollback, successful publication and
unchanged state on rejection. Counters refuse overflow. There are no
application axioms or proof exemptions. The AnTT default tactic discharges
the clauses. [The Rust-dialect driver](src/main.rt) selects slots, tracks
flights by ticket, serializes calls and handles IO. The replay exercises
that glue and Python adapter. They are outside the proved transition claims.

The proof assumes neither a deadline nor eventual DMA completion. Progress
requires delivery of quiescent outcomes and eventual release by readers.
The controller does not validate CUDA bytes, enforce allocation in other
pools, choose eviction victims or establish a common recoverable prefix for
multiple pages or recurrent state. A hybrid consumer must separately verify
that the KV pages and matching checkpoint have all arrived before resuming.

## Reproduce

On the [pinned Linux toolchain](../../docs/build.md), from the project root,
use a new output directory and the project Python environment.

```bash
run=$(mktemp -d)
tools/build_protocols.sh "$RATTLE" "$run/checked" hicache
.venv/bin/python -B -m protocols.hicache.replay "$run/checked/hicache"
```

An empty stdin runs the binary's own replay. The Python replay adds competing
readers, failed loads, stale and reordered completions, eviction pressure and
two deterministic 12,000-step traces against an independent ledger. It checks
all three GPU and two CPU slots after every step.

For negative controls, create a new scratch crate for each variant with
`.venv/bin/python -B protocols/hicache/controls.py "$run/$variant" "$variant"`.
Stage each crate in isolation as `pilot/hicache` in a scratch Rattle tree.
Run the checked `bazel build //pilot/hicache:sgl` and inspect the named goal.
Build clean before and after, requiring the executable to match its verdict.
Never run a cached executable after a failed build.

| Variant | Deliberate change | Expected rejected clause |
| --- | --- | --- |
| clean | Unmodified input | Build and replay pass |
| contract | Assert failed transfers also publish | finish · commit |
| dma | Evict while the source is in DMA | evict · idle |
| stale | Omit destination generation check | finish · fenced |
| partial | Publish the key at reservation | issue · staged |

## Upstream design choices

- [SGLang transfer submission](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/mem_cache/l2_transfer.py#L163-L208)
  orders producer, transfer and completion events and drains streams on a
  submission error. Those responsibilities stay with the CUDA runtime here.
- [TokenSpeed write-back](https://github.com/lightseekorg/tokenspeed/blob/618fe9d4fd13372fcd72357798655a75fcbf218d/tokenspeed-scheduler/csrc/cache/tier/transfer_manager.cpp#L283-L335)
  publishes on acknowledgement and ignores duplicate operations. Its
  [delayed acknowledgement tests](https://github.com/lightseekorg/tokenspeed/blob/618fe9d4fd13372fcd72357798655a75fcbf218d/tokenspeed-scheduler/tests/cpp/test_cache_coordinator_write_back.cpp#L2368-L2440)
  motivate the pressure replay. Here both directions always pin both
  endpoints and support retry after a quiescent failure. One ticket covers
  a complete page, foregoing multi-segment publication and destination sharing.
- [SGLang hybrid matching](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L196-L239)
  separates KV coverage from checkpoint availability. A ready page alone
  cannot authorize hybrid resume.
