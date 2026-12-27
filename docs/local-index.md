# Native per-frontend routing

Each indexed [native frontend](native.md#run-the-cpu-test) starts its own
Rattle route process to score GPU and CPU snapshots from its token hosts.
By default it looks up page hashes in one [map](../protocols/route/src/main.rt)
per worker. Add `--crtc` to walk one compressed radix tree shared across
workers in that frontend. Both charge for queued work, missing pages and CPU
restores. [Stock Dynamo](dynamo.md) runs its own router.

Start two [device workers](device.md) with the same model, tokenizer,
page width and KV semantics. Build `ROUTE` with the
[optional protocol executables](build.md#local-build). With workers on
ports 9111 and 9112, run each command in its own terminal.

```sh
"$BINARY" --serve 9011 9111 --route-epoch 1
"$BINARY" --serve 9012 9112 --route-epoch 1
"$FRONTEND" 9011,9012 9021 Qwen3-0.6B "$MODEL" "$ROUTE" 11 --crtc
"$FRONTEND" 9011,9012 9022 Qwen3-0.6B "$MODEL" "$ROUTE" 12 --crtc
```

Give a replacement host a strictly larger positive u64 epoch at the same
port. Assign a unique positive u32 instance to each frontend launch for
the lifetime of these hosts. The private worker ID combines that instance
with a checked u32 per-lookup counter. Abandon unused IDs after cancellation.
Send any public abort to the original frontend. It posts the full token
array once and closes the generation socket on Stop. The host rechecks
radix lineage at admission and matches CPU images by exact token vector.

## Snapshot contract

`GET /routing` is private and disabled without `--route-epoch`. An enabled
host samples active plus waiting requests, acknowledged GPU edges and
retained CPU images in one reactor turn. Its JSON array is
`[1,16,epoch,sequence,pressure,gpu_count,cpu_count,...gpu_keys,...cpu_keys]`.

The tree polls `GET /routing/v2` under the same flag. It returns
`[2,16,epoch,sequence,pressure,gpu_count,cpu_count,...pairs]`, one
`parent_key,key` pair per page with the GPU group first. Order within
each group is arbitrary. Both versions use the same sequence counter.
Every sample increments the sequence. Drain, request-ID exhaustion and
snapshot sequence exhaustion return 503. HiCache hashes each CPU prefix
once on publication and removes it on eviction. GPU credit takes
precedence for a copy resident in both tiers.

Each key starts at 0xcbf29ce484222325 and folds all u32 tokens from the
root to a full page, XORing each token into the key then multiplying by
0x100000001b3 modulo 2⁶⁴. This private 16-token encoding is independent of
the Python and Dynamo hash namespaces. The keys reveal equality, may
collide and give no authority to read a page. Use trusted loopback.

The frontend starts `route --live INSTANCE 250 PORT...` or replaces
`--live` with `--crtc`. One poller per
host fetches complete snapshots outside the index lock, with a 750 ms
network budget and a 17 KiB (v1) or 33 KiB (v2) frame bound. Up to 32 static slots are allowed.
A malformed reply, older version or failed poll excludes a slot without
forgetting the watermark. Duplicates cannot renew eligibility. A slot
also expires after three seconds. Any later valid newer snapshot repairs
it, including after skipped observations. There are no incremental deltas
on this path. With a stable reachable host, eventual successful sampling
and fair scheduling, frontends converge on the same advertised pressure
and membership after changes stop. Sample sequence numbers can differ.
Generation requires an eligible slot, including on startup.

## Concurrent compressed radix tree

The [tree](../protocols/route/src/radix.rt) compresses unary paths and keeps
per-worker GPU and total prefix lengths, including stops inside a run.
Each lookup compares the full sequence of hashes along one path. The last
prompt token is reserved for logits, so at most 63 pages count. A CPU page
can outlive its parent. An orphan or a GPU page below a CPU page cannot
extend a match. Cycles, duplicate keys, the root sentinel as a child and
missing immediate GPU parents invalidate a snapshot.

[Publication](../protocols/route/src/crtc.rt) serializes writers. A reader
pins one immutable view under a short lock, then walks it without holding
the lock. A concurrent split, restore or restart can leave that reader
with an older answer. Its queue, version and tier counts come from one
view. Worker samples in a view can be from different times. Identical
page maps within an epoch retain their original topology stamp across
pressure updates. A changed map copies the root table and affected branches.
Failed polls immediately hide the worker in the next publication. At most
one deferred trim is pending, processed on the next poll after checking
the worker and version again. Old views survive while readers hold them.

[Checked rules](../protocols/route/README.md#verification-scope) govern
credit, versions, cutoffs, cost and delayed deletion. Correct tree
construction, immutable publication, monotonic time, fingerprint generation,
delivery and exact worker revalidation are integration assumptions.
A 128-entry Rust queue bounds pending consultations. The pipe reader drains
any started exchange even if the caller disconnects. A broken index fails
closed and requires a fresh frontend instance.

## Local checks

```sh
.venv/bin/python -B -m protocols.route.test_index "$ROUTE"
.venv/bin/python -B -m tests.crtc "$ROUTE"
.venv/bin/python -B -m tests.local_index "$BINARY" "$ROUTE"
.venv/bin/python -B -m tests.local_index "$BINARY" "$ROUTE" --frontend "$FRONTEND"
```

In manual mode (poll interval zero), `R` reconciles all slots. The tree also
accepts `stats` to count compressed runs, stored page keys and owner records.
These diagnostics do not allocate a request ID.

The CRTC suite compares real pipe replies to a token-path oracle, pauses
mid-response, replaces workers and exercises expiry and cleanup at 32 slots.
The CPU fixture holds real host device replies. It checks diverging views,
pressure, GPU drops, CPU restores, same-port replacement, malformed and
duplicate snapshots, and reconciliation. The optional test runs two frontend
instances in sequence and checks readiness, disjoint IDs, SSE disconnect
and recovery, and suppression of retry after a midstream device failure.

`modesNative6` passed the native fixture and indexed tool-call test.
`modesRoute6` used an independent incremental-event replay with 2,048
routing choices, 534 dropped updates and 667 detected gaps. The live
snapshot poller reconciles by replacing a whole snapshot. The current
scope is static discovery, per-frontend request ownership and KV-only
routing. The checks measure routing behavior under controlled CPU workloads.
