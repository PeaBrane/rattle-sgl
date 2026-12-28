# Per-frontend KV hints

Each indexed native frontend starts its own persistent `route` process.
Static slot numbers identify workers in one model, tokenizer and page-size
namespace. Both live modes use the concurrent compressed radix tree (CRTC).
`route --crtc` reads v2 snapshots. `route --peer` reads v3 snapshots and can
return an optional donor and page range with the destination and diagnostics.
Either version accepts up to 256 GPU and 1,024 CPU edges per worker in a
bounded 54 KiB HTTP response buffer.
The Rust frontend forwards that hint with the complete prompt. The
worker checks token contents and parent links against its own cache
and pins pages before using them. See the
[live snapshot protocol](../../docs/local-index.md).
The flat map is used for offline delta replay with its own encoding and
an independent Python oracle.

With the [pinned Linux build environment](../../docs/build.md), run from the
project root and use a fresh output directory.

```bash
run=$(mktemp -d)
tools/build_protocols.sh "$RATTLE" "$run/bin" route
.venv/bin/python -B -m protocols.route.test_index "$run/bin/route"
```

## Delta replay producer contract

- Increment the worker's unsigned 64-bit epoch at replacement. Give every
  change to pressure or residency a new, contiguous unsigned 64-bit sequence
  number within that epoch. Never wrap or reuse a version. A snapshot
  describes the entire advertised row at that version, including pressure.
- Use one disposition per page per publication. A put replaces the prior
  tier. Prefer GPU for simultaneous copies. A newly put ancestor needs a
  fresh observation of its retained descendants in the same batch or later.
  A snapshot refreshes them together. Without that rule an evicted parent
  could silently revive a stale child when reinserted.
- `page_keys(tokens, page_size)` hashes the width and all tokens through
  each complete page as little-endian u32 words. The digest is 8-byte
  BLAKE2b with personalization `sgl-route-v1`, read as little-endian u64.
  Queries omit the final prompt token to leave work for logits. Fingerprints
  can collide and can reveal prompt equality. Keep this channel private.
- Each worker can advertise up to 65,536 pages. A delta exceeding that
  resident limit invalidates the row. Malformed or oversized messages are
  rejected by the [adapter](index.py) before writing to the private pipe.
  Exclude the affected worker until a valid snapshot arrives.

## Delta replay ordering and choice

Old epochs, lower sequence numbers and repeated deltas leave the row
unchanged. A jump in sequence, a new epoch without a snapshot or any newer
delta on an unready row clears the estimate and advances its watermark.
Only a snapshot at or above that watermark restores readiness. A dropped
last event creates no visible gap. Periodic snapshots are necessary even
when no further events arrive. Once writes stop and every frontend applies
the final complete snapshot, their rows agree. Progress depends on delivery,
stable membership and a trustworthy producer.

For each available row, scan the rooted keys in order. Stop at the first
missing page, older observation than the parent, or GPU page after a CPU
page. The cost is 4 per queued or running request, 2 per miss and 1 per
CPU page. Ready rows win over unready rows. Among equal costs, or with
no ready row, pick the first available slot cyclically from the sticky
slot. Exclusion takes precedence. These weights are heuristic. The index
estimates a dense KV prefix and has no recurrent-state checkpoint feed.

## Verification scope

[policy.rt](src/policy.rt), [coherence.rt](src/coherence.rt) and
[peer.rt](src/peer.rt) define the total Rattle functions. The replay map
uses `advance` and `extend`. The CRTC uses `publish`, `split`, `credit`
and `reclaim`. Both use `cost` and `prefer`. The peer mode adds
`eligible` and `quote` to the live choice. The AnTT contracts specify
these decisions given the inputs supplied.

| Function | Checked property |
| --- | --- |
| `advance` | Nondecreasing version, unchanged stale rows, exact refresh, contiguous patch eligibility, invalidation and pressure reset on gaps or restart |
| `extend` | Eligible tier and observation order, one more page of credit within bounds, rejection of stale descendants |
| `cost` | Invalid-count rejection, exact charge and credit, arithmetic safety for all u32 inputs |
| `prefer` | Strict improvement among ready rows, readiness priority and stable ties |
| `publish` | Strictly newer snapshot replaces, duplicate retains, rollback invalidates |
| `split` | Clip both tier boundaries at the fork and preserve suffix membership exactly for longer owners |
| `credit` | Require matching topology stamps, eligibility, age below three seconds and bounded endpoints. Clip GPU and total credit to the matched prefix |
| `reclaim` | Delete only an inactive worker with the exact retired epoch and sequence |
| `eligible` | Require different slots, a shared nonzero domain, a fresh donor and at least two more queued or running requests on the donor |
| `quote` | Bound the fetch range after the credited local prefix and charge for the remaining misses, local CPU reuse and peer transfer |

The Rust-dialect [map, scan and pipe](src/main.rt), [tree](src/radix.rt)
and [concurrent view](src/crtc.rt) supply the trusted views and inputs.
Their integration relies on correct snapshot publication, frontend hint
forwarding, exact-prefix checks and truthful transfer completion at
the workers. Convergence depends on eventual delivery. The
[replay](test_index.py) records complete publisher histories
independently of delta application. It compares two isolated index
processes with a longest-prefix oracle under delayed, lost and repeated
events, replacements and snapshots. Directed checks cover detached
children, tier changes, exclusions, full capacity and integer boundaries.

## Design references

[Dynamo CRTC](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/router/kv-indexer/src/concurrent_radix_tree_compressed/README.md)
informs the compressed runs, partial coverage and deferred cleanup.
Our implementation publishes one immutable root with exact worker cutoffs.
It trades extra work on changed snapshots for coherent reads across splits.
Stock Dynamo uses its own index.

[Dynamo's recovery cursor](https://github.com/ai-dynamo/dynamo/blob/cd28951461be19b7e391188499ccd7318649d023/lib/router/state-sync/src/indexer/recovery/worker_query_state.rs#L66-L137)
tracks live events during repair. This smaller protocol keeps only a
watermark and requires a complete refresh after a gap. As in
[TokenSpeed's tier tests](https://github.com/lightseekorg/tokenspeed/blob/618fe9d4fd13372fcd72357798655a75fcbf218d/tokenspeed-scheduler/tests/cpp/test_kv_event_prefix_view.cpp#L104-L141),
a CPU continuation can extend a GPU prefix. A restored parent here requires
new child evidence. [SGLang's publisher](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/managers/scheduler_components/kv_events_publisher.py#L213-L220)
batches cache events. This protocol includes pressure in the versioned row.
[AISimulate's burst test](https://github.com/ai-dynamo/aisim/blob/949b38b8f17999ed6500f7d28f9a3559e76ec530/crates/core/src/replay/core/round_robin.rs#L948-L1014)
also accounts for dispatches between reports. Here the queue is sampled
at publication, so simultaneous frontends can favor the same worker.
