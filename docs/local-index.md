# Native per-frontend routing

Each indexed [native frontend](native.md#run-the-cpu-test) starts its own
Rattle route process to score GPU and CPU snapshots from its token hosts.
The [index](../protocols/route/src/main.rt) keeps one hash map per worker.
It walks the prompt's page hashes in order and charges for queued work,
missing pages and CPU restores. [Stock Dynamo](dynamo.md) runs its own router.

Start two [device workers](device.md) with the same model, tokenizer,
page width and KV semantics. Build `ROUTE` with the
[optional protocol executables](build.md#local-build). With workers on
ports 9111 and 9112, run each command in its own terminal.

```sh
"$BINARY" --serve 9011 9111 --route-epoch 1
"$BINARY" --serve 9012 9112 --route-epoch 1
"$FRONTEND" 9011,9012 9021 Qwen3-0.6B "$MODEL" "$ROUTE" 11
"$FRONTEND" 9011,9012 9022 Qwen3-0.6B "$MODEL" "$ROUTE" 12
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
Every sample increments the sequence. Drain, request-ID exhaustion and
snapshot sequence exhaustion return 503. HiCache hashes each CPU prefix
once on publication and removes it on eviction. GPU credit takes
precedence for a copy resident in both tiers.

Each key starts at 0xcbf29ce484222325 and folds all u32 tokens from the
root to a full page, XORing each token into the key then multiplying by
0x100000001b3 modulo 2⁶⁴. This private 16-token encoding is independent of
the Python and Dynamo hash namespaces. The keys reveal equality, may
collide and give no authority to read a page. Use trusted loopback.

The frontend starts `route --live INSTANCE 250 PORT...`. One poller per
host fetches complete snapshots outside the index lock, with a 750 ms
network budget and a 17 KiB frame bound. Up to 32 static slots are allowed.
A malformed reply, older version or failed poll excludes a slot without
forgetting the watermark. Duplicates cannot renew eligibility. A slot
also expires after three seconds. Any later valid newer snapshot repairs
it, including after skipped observations. There are no incremental deltas
on this path. With a stable reachable host, eventual successful sampling
and fair scheduling, frontends converge on the same advertised pressure
and membership after changes stop. Sample sequence numbers can differ.
Generation requires an eligible slot, including on startup.

The [shared routing policy](../protocols/route/README.md) checks version updates,
prefix extension, cost and preference. The live adapter feeds full snapshots
to the same selector and leaves one prompt token for logits. Readiness,
deadlines, fingerprint generation, map contents, polling, pipe synchronization,
delivery, process identity and exact worker revalidation remain integration
obligations.
A 128-entry Rust queue bounds pending consultations. The pipe reader drains
any started exchange even if the caller disconnects. A broken index fails
closed and requires a fresh frontend instance.

## Local checks

```sh
.venv/bin/python -B -m protocols.route.test_index "$ROUTE"
.venv/bin/python -B -m tests.local_index "$BINARY" "$ROUTE"
.venv/bin/python -B -m tests.local_index "$BINARY" "$ROUTE" --frontend "$FRONTEND"
```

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
