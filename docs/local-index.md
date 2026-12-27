# Native per-frontend routing

The optional route process belongs to one native frontend. It reads private
snapshots from the Rattle token hosts. The ordinary single-port frontend,
the original route pipe and the Dynamo worker's separate `/cache` endpoint
still work independently.

Start the workers as in [the reactor guide](reactor.md), with the same model,
tokenizer, page width and KV semantics. For example, given two worker
ports 9111 and 9112 and [native frontend assets](native.md), run each command
in its own terminal.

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
Send any public abort to the original frontend. The generation socket owns
the worker request and its closure requests Stop. There is one POST carrying
the original token array. The worker rechecks the radix lineage at admission
and checks CPU images by exact token vector. Hints have no field on that POST.

## Snapshot contract

`GET /routing` is private and disabled without `--route-epoch`. An enabled
host samples active plus waiting requests, acknowledged GPU edges and
retained CPU images in one reactor turn. Its compact JSON array is
`[1,16,epoch,sequence,pressure,gpu_count,cpu_count,...gpu_keys,...cpu_keys]`.
No storage IDs cross this channel. The host increments its sequence on
every sample and returns 503 on drain, request-ID exhaustion or snapshot
sequence exhaustion. The HiCache path
hashes each CPU prefix once on publication. Eviction removes its exact
index membership. GPU credit wins for a copy resident in both tiers.

Each key starts at 0xcbf29ce484222325 and folds all u32 tokens from the
root to a full page, XORing each token into the key then multiplying by
0x100000001b3 modulo 2⁶⁴. This advisory encoding is specific to this
16-token private protocol. Keep it isolated from the Python and Dynamo
hash namespaces. Hashes reveal equality and may collide. Only use trusted
loopback processes.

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
All slots unavailable, including before first refresh, rejects generation.

The [original policy](../protocols/route/README.md) checks version updates,
prefix extension, cost and preference. The live adapter supplies full
snapshots and uses the same map and selector. It leaves one prompt token
for logits. Readiness, deadlines, fingerprint generation, map contents,
polling, pipe synchronization, delivery, process identity and exact worker
revalidation still require integration tests and caller assumptions.
A 128-entry Rust queue bounds pending consultations. The pipe reader drains
any started exchange even if the caller disconnects. A broken index fails
closed and requires a fresh frontend instance.

## Local checks

```sh
.venv/bin/python -B -m protocols.route.test_index "$ROUTE"
.venv/bin/python -B -m tests.local_index "$BINARY" "$ROUTE"
.venv/bin/python -B -m tests.local_index "$BINARY" "$ROUTE" --frontend "$FRONTEND"
```

The CPU fixture holds actual host device replies. It checks diverging views,
pressure, GPU drops, CPU restores, stale routing across process replacement,
duplicate and malformed frames, and automatic reconciliation. The optional
native test runs two frontend instances in sequence. It checks readiness,
disjoint instance IDs, a held SSE disconnect and follow-up generation.
It also cuts a device connection mid-stream to check that the other
host receives no retry. There is no dynamic discovery, cross-frontend
deduplication, recurrent checkpoint model or measured performance claim.

`modesNative6` passed both the native fixture and the indexed tool-call
test. In `modesRoute6`, the independent replay made 2,048 routing choices,
including 534 dropped updates and 667 detected gaps. The two-frontend
test exercised interrupted streams and recovery. The live snapshot
test covered pressure, stale GPU hints, restoration from CPU and a cold
restart on the same port. The lost incremental events belong to the replay.
Live polling recovers by replacing an entire snapshot.
