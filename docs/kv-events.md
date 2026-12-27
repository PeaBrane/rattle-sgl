# Native KV publication

The [Dynamo worker](dynamo.md) consumes the integrated Rattle host's
opt-in `GET /cache` snapshot. The response contains prompt and generated
token IDs. Use a trusted, isolated loopback network. Ordinary token hosts
return 404 for this route unless started with `--kv-events`.

[Pool::snapshot](../src/cache.rt) traverses the live radix tree in one
event-loop turn. It emits at most 256 full, acknowledged edges in
parent-first order. Each record is a parent index and 16 token IDs.
Index 0 denotes the root and the first record has index 1. The indices
expire with the response. They never identify a device allocation.
Reservations, partial pages, duplicate private suffixes, and a cancelled
in-flight write do not become new edges. Earlier acknowledged edges can
remain reusable after cancellation.

The [Rust publisher](../native/worker/src/events.rs) polls every 100 ms.
It validates the snapshot and matches each edge by the identity of its
parent and all 16 tokens. Dynamo's [sequence hash](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/router/kv-hashing/src/routing.rs)
gives identical prefixes stable IDs across replicas, traversal order
changes and reinsertion. Zero, duplicate IDs and conflicting edges in
the previous or current snapshot fail closed. This bounded check cannot
exclude collisions with forgotten edges. Hashes are routing hints only.
Removals run child first and stores run parent first. Dynamo's
[block conversion](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/router/kv-events/src/zmq_wire/convert.rs#L424-L458)
computes local token hashes. The Rust engine hands a batch to the
[runtime publisher](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/backends/common/src/kv_publisher/mod.rs#L630-L654)
for rank 0. The worker reports pinned pages as non-evictable load out of
256 every 200 ms. A full but evictable tree can have zero pins.

Snapshots can skip short-lived transitions. A malformed or unavailable
cache snapshot or a closed publish channel signals engine loss. Missing
load samples can leave stale gauges. Delivery, buffering, reconciliation
and worker discovery belong to Dynamo. Its publisher queue is outside
the Rattle bounds. A successful enqueue does not establish delivery or
eventual convergence. The worker rechecks the whole prefix locally on
every admission. A stale score can waste work and cannot authorize a
page read. The feed covers one model, one rank and the primary cache
only. It carries no CPU-tier or recurrent checkpoint promises.

The [host test](../tests/reactor.py) withholds acknowledgments across a
cancel, checks default denial and verifies a fork. The Rust unit test
covers reordering, invalid ancestry, replacement, two independent indexes,
reinsertion and a forced identity conflict. The
[frontend test](../tests/dynamo_native.py) checks the consumer's actual
`dynamo_component_kv_cache_events_applied` counter for both stores and
evictions on a controlled CPU worker. Serialization, observation and
Dynamo's index are tested integration code outside the transition proofs.
