# KV events for stock Dynamo

The [Dynamo worker](dynamo.md#one-host-deployment) publishes GPU KV stores,
removals and pinned-page load for stock Dynamo routing. It reads the
token host on trusted loopback. The [standalone frontend's local index](local-index.md)
uses `/routing/v2`, `/routing/v3` or `/routing/v4` for GPU, CPU and peer
hints. Those feeds use their own encodings and version checks.

## Enable and inspect

Start the token host with `--kv-events`. `rattle-worker` checks
`GET /cache` during registration, so the host must be reachable and
return a valid snapshot. HTTP 404 means the route is disabled. Keep the
route private because it exposes prompt and generated token IDs.

With the ports in the [one-host example](dynamo.md#one-host-deployment),
count resident edges locally and inspect Dynamo's applied-event counter
after issuing a request that fills a cache page.

```sh
curl -fsS http://127.0.0.1:9010/cache | jq length
curl -fsS http://127.0.0.1:8000/metrics | rg '^dynamo_component_kv_cache_events_applied\{'
```

The counter is labeled by `event_type` (`stored` or `removed`) and
`status`. A fresh host can return an empty array. Short-lived changes
between polls can be skipped.

## Snapshot and publication

[`Pool::snapshot`](../src/cache.rt) traverses the live radix tree in one
event-loop turn. The JSON array holds up to 256 `[parent_index, token_ids]`
records in parent-first order. Each record describes a full, acknowledged
page of 16 tokens. Indices are local to one response, with 0 for the root
and 1 for the first record. Pending or cancelled in-flight writes, partial
pages and private suffixes stay outside the published tree. Earlier
acknowledged edges can remain reusable after cancellation.

The [Rust publisher](../native/worker/src/events.rs) waits 100 ms between polls.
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
for rank 0. The worker samples pinned pages as non-evictable load out of
256 with a 200 ms delay between samples. A full but evictable tree can
have zero pins.

A malformed or unavailable cache snapshot or a closed publish channel
signals engine loss. Missing load samples can leave stale gauges. The
native publication path covers one model, one rank and GPU KV. Dynamo
owns discovery, buffering, delivery and reconciliation. Convergence depends
on upstream progress. The Rattle host rechecks the whole prefix at
admission before reusing any page.

## Verify

The [host test](../tests/reactor.py) withholds acknowledgments across
cancellation, checks the disabled route and verifies a fork.

```sh
.venv/bin/python -B -m tests.reactor --binary "$BINARY"
```

The [worker and stock frontend checks](dynamo.md#build-and-verify-on-linux)
exercise reordering, invalid ancestry, replacement, independent replicas,
reinsertion and a forced hash collision. The controlled CPU integration
test checks that Dynamo actually applied both stores and removals.
Serialization, publisher queues and Dynamo's index remain outside the
transition proofs.
