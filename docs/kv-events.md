# Native KV publication

The [Dynamo worker](dynamo.md#one-host-deployment) polls the token host's
`GET /cache` snapshot. This route returns 404 by default. Enable it with
`--kv-events` on trusted loopback because it exposes prompt and generated IDs.

[Pool::snapshot](../src/cache.rt) traverses the live radix tree in one
event-loop turn. It emits at most 256 full, acknowledged edges in
parent-first order, each with a parent index and 16 token IDs. The indices
are local to the response, with 0 for the root and 1 for the first record.
Reservations, partial pages, duplicate private suffixes, and a cancelled
in-flight write do not become new edges. Earlier acknowledged edges can
remain reusable after cancellation.

The [Rust publisher](../native/worker/src/events.rs) polls every 100 ms.
It validates the snapshot and matches each edge by the identity of its
parent and all 16 tokens. Dynamo's [sequence hash](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/router/kv-hashing/src/routing.rs)
gives identical prefixes stable IDs across replicas, traversal order
changes and reinsertion. It rejects zero and duplicate IDs in the new
snapshot and lineage conflicts with the last snapshot. Forgotten edges
can collide. Treat all hashes as routing hints.
Removals run child first and stores run parent first. Dynamo's
[block conversion](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/router/kv-events/src/zmq_wire/convert.rs#L424-L458)
computes local token hashes. The Rust engine hands a batch to the
[runtime publisher](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/backends/common/src/kv_publisher/mod.rs#L630-L654)
for rank 0. The worker reports pinned pages as non-evictable load out of
256 every 200 ms. A full but evictable tree can have zero pins.

Snapshots can skip short-lived transitions. A malformed or unavailable
cache snapshot or a closed publish channel signals engine loss. Missing
load samples can leave stale gauges. Dynamo owns discovery, buffering,
delivery and reconciliation. Its queue lies outside the Rattle bounds.
Actual delivery and convergence require upstream progress. The host
rechecks the whole prefix at admission. This feed covers one model, one
rank and GPU KV. See the [local index](local-index.md) for CPU-tier hints.

The [host test](../tests/reactor.py) withholds acknowledgments across a
cancel, checks default denial and verifies a fork. The Rust unit test
covers reordering, invalid ancestry, replacement, two independent indexes,
reinsertion and a forced identity conflict. The
[frontend test](../tests/dynamo_native.py) checks the consumer's actual
`dynamo_component_kv_cache_events_applied` counter for both stores and
evictions on a controlled CPU worker. Serialization, observation and
Dynamo's index are tested integration code outside the transition proofs.
