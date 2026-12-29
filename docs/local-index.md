# Native per-frontend routing

Each indexed [Rust frontend](native.md) starts its own Rattle route process.
Its concurrent compressed radix tree (CRTC) scores GPU hits, CPU hits and
queue pressure across a static set of token hosts. A route is a placement
hint. The selected host revalidates cache use against the full prompt.
[Stock Dynamo](dynamo.md) uses its own router.

| Frontend mode | Polls | Placement |
| --- | --- | --- |
| Default indexed mode or `--crtc` | `/routing/v2` | Local GPU and CPU credit with fixed costs |
| `--peer` | `/routing/v3` | Local credit and optional peer pulls with fixed costs |
| `--adaptive-routing` | `/routing/v4` | Measured service costs when all eligible hosts are warm, with optional peer pulls |

Pass `--route-epoch N` to every token host. Use the
[`--adaptive-routing` host flag](pressure.md#learning-when-to-reuse) to
collect service samples for v4. To use v3 or enable peer pulls in v4,
run compatible [peer hosts](hicache.md#peer-kv-pulls) with matching
nonzero domains.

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
Send a client abort to the frontend handling that stream. It posts the
full token array once and closes the token socket on Stop.

## Snapshot contract

`GET /routing` is the legacy v1 diagnostic endpoint. An enabled host
samples active plus waiting requests, acknowledged GPU edges and retained
CPU images in one reactor turn. Its v1 JSON array is
`[1,16,epoch,sequence,pressure,gpu_count,cpu_count,...gpu_keys,...cpu_keys]`.

The default CRTC mode polls `GET /routing/v2`. It returns
`[2,16,epoch,sequence,pressure,gpu_count,cpu_count,...pairs]`, one
`parent_key,key` pair per page with the GPU group first. Order within
each group is arbitrary. [V3](#peer-routing) adds a domain. V4 keeps
that field and adds five [service estimates](pressure.md#learning-when-to-reuse)
in microseconds before the pairs. All versions use the same sequence counter.
Every sample increments the sequence. Drain, request-ID exhaustion and
snapshot sequence exhaustion return 503. HiCache hashes each CPU prefix
once on publication and removes it on eviction. GPU credit takes
precedence for a copy resident in both tiers.

Each key starts at 0xcbf29ce484222325 and folds all u32 tokens from the
root to a full page, XORing each token into the key then multiplying by
0x100000001b3 modulo 2⁶⁴. This private 16-token encoding is independent of
the Python and Dynamo hash namespaces. The keys reveal equality, may
collide and give no authority to read a page. Use trusted loopback.

The frontend starts `route --crtc INSTANCE 250 PORT...`. One poller per
loopback host fetches complete snapshots outside the index lock, with a
750 ms network budget and a 54 KiB frame bound. Up to 32 static slots are
allowed. A split worker can advertise at most 256 GPU and 1,024 CPU
edges across its two host arenas. Upgrade the index before workers since
older readers reject snapshots with more than 512 CPU edges.
A malformed reply, older version or failed poll excludes a slot without
forgetting the watermark. Duplicates cannot renew eligibility. A slot
also expires after three seconds. Any later valid newer snapshot repairs
it, including after skipped observations. There are no incremental deltas
on this path. With a stable reachable host, eventual successful sampling
and fair scheduling, frontends converge on the same advertised pressure
and membership after changes stop. Sample sequence numbers can differ.
Generation requires an eligible slot, including on startup.

## Peer routing

With [peer hosts](hicache.md#peer-kv-pulls), the frontend flag `--peer`
starts `route --peer INSTANCE 250 PORT...`. The same CRTC polls
`GET /routing/v3`. Its array is
`[3,16,epoch,sequence,pressure,gpu_count,cpu_count,domain,...pairs]`.
The CPU group lists exportable host images. The GPU and CPU groups can
contain the same edge. That edge counts once as GPU for local routing
and remains eligible as a CPU export.

The [checked quote](../protocols/route/src/peer.rt) requires a fresh
donor in the same nonzero domain with sampled pressure at least two
above the destination's. An offer covers contiguous exportable pages
immediately after the destination's locally credited prefix. The heuristic
charges one unit for each restore and another half unit per network page.
Local service wins ties against a fetch. Sticky order breaks other ties.
The Rust frontend validates the selected slot, epochs and page bounds,
resolves the donor slot to a configured port and sends the full prompt
with the optional hint. The private generation body begins
`peer TARGET_EPOCH DONOR_PORT DONOR_EPOCH FROM_PAGE TO_PAGE LIMIT`
and then lists the prompt IDs. Page offsets are zero-based and
`TO_PAGE` is exclusive.

Rattle rechecks residency from the full prompt, with local CPU restore
taking priority. The donor compares the exact token prefix before
granting access. Stale or unavailable offers can fall back to local
computation. Use the private endpoints and trusted static peers.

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
.venv/bin/python -B -m tests.adaptive_route "$ROUTE"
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
snapshot poller reconciles by replacing a whole snapshot. The
[peer fixture](../tests/peer_cache.py) checks routing hints with static
workers, bounded imports, and local fallback. A three-worker case
checks that a cold replica fetching 63 remote pages cannot outrank an
equally idle replica with the same pages already in CPU memory.
Another case checks the local tie break.
