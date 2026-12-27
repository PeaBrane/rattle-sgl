# Local completion routing

Each frontend owns one private `route` process and an ordered list of worker
ports. Each worker owns its own `sgl` scheduler and physical pages. Both roles
listen on loopback for trusted clients. There is no shared index service.

Run these in separate terminals with the compiled scheduler and
[`protocols/route`](../protocols/route) executable. The HTTP runtime uses
aiohttp. The mock backend needs no weights.

```sh
.venv/bin/python -m serving.router worker --binary ./sgl --epoch 1 --port 8101
.venv/bin/python -m serving.router worker --binary ./sgl --epoch 1 --port 8102
.venv/bin/python -m serving.router frontend --index ./route --workers 8101 8102 --port 8001
.venv/bin/python -m serving.router frontend --index ./route --workers 8101 8102 --port 8002
curl -iN http://127.0.0.1:8001/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"A shared prefix for both replicas","stream":true,"request_id":"demo"}'
```

Keep the same worker order, model weights, tokenizer, page size and generation
settings across the group. For the Qwen backend pass the same local model
directory to every process with `--model`. Frontends load only the tokenizer.
Model name and page size are checked on refresh. Operators must increase the
positive `--epoch` on each replacement of a worker at a given port. Reusing an
epoch can mask a restart.

## What is measured

The worker wraps [the completion server](http.md). On a poll, the batch worker checks
recently served full prompt pages through the scheduler's read-only
`Driver.lookup`. A dummy trailing token makes the final full page eligible
for that probe. The worker retains at most 64 distinct prompt prefixes and
at most a pool's worth of candidate tokens. Eviction, cancellation or
concurrent writes can change the answer. This projection can also miss
generated suffixes, in-flight prompts and older cached prefixes.

Each poll samples current pressure and the latest residency view. Pressure
counts accepted requests in batch mode, or a busy slot in HiCache mode.
The worker retains the latest
delta and increments its sequence on a change. Each frontend takes a full
snapshot at startup, polls every 250 ms by default, reconciles every 20
polls and requests a fresh snapshot after a gap or a replacement. A failed
poll removes that worker from selection until a successful snapshot.
An equal-version delta confirms a duplicate. A polled endpoint that
reports an older incarnation or sequence loses eligibility immediately.
The index keeps its high watermark so an obsolete snapshot cannot
re-enable the replica.
`POST /routing` on a frontend forces a poll and reports per-worker counters.
Add `?full` to force snapshots. `--poll-ms 0` gives tests manual control.
Worker `GET /routing` and `GET /routing?full` return the latest delta and
snapshot respectively. Only rooted page hashes cross the hint channel.

Conditional convergence requires stable membership and worker state, an
increasing incarnation on restart and successful full snapshots reaching
each frontend. It concerns the bounded advertised projection. During a
partition frontends may disagree. They never consult one another on a
completion.

## Selecting a worker

The frontend leaves the last token for logits. It uses the first eligible
rooted page hash for stickiness, or the first token for short prompts.
Among ready reachable workers the Rattle policy minimizes four units per
outstanding request, two per missed page and one per CPU page. A GPU hit
costs zero. Ties follow cyclic order from the sticky slot. Unreachable
workers are excluded. The index accepts a GPU prefix followed by a CPU
suffix and stops at a missing or stale edge. These are policy weights, with
no latency calibration.

`X-Replica` is the zero-based slot in `--workers`. `X-Hint-Epoch`,
`X-Hint-Queue`, `X-Hint-GPU-Pages` and `X-Hint-CPU-Pages` report the index
view at dispatch. The standard worker advertises its primary pool in the
GPU field, even with mock storage. Inspect actual worker reuse at
`GET /metrics` under `driver.hits` for GPU tokens and
`execution.stats.restores` for transfers from host pages.

Every dispatch carries the original complete prompt. Only the worker can
reuse pages, by exact token and parent checks in its own scheduler. A stale
hint or hash collision can waste work or cause queueing. It cannot specify
an offset, skip prefill or identify physical pages.

## Live host pages

Run one worker at each of two ports on a CUDA host. Give each process
its own scheduler and [HiCache controller](hicache.md) instance.
Use identical model weights and tokenizer files for all processes.

```sh
.venv/bin/python -m serving.router worker --port 8100 --epoch 1 \
  --binary "$BINARY" --model "$MODEL_DIR" --batch-size 1 \
  --hicache-controller "$CONTROLLERS/hicache" --num-pages 96 --cpu-pages 8
# In another terminal, repeat at port 8101. Then start each frontend on a distinct port.
.venv/bin/python -m serving.router frontend --port 8090 --workers 8100 8101 \
  --index "$CONTROLLERS/route" --model "$MODEL_DIR"
```

The serialized model thread publishes an immutable snapshot after the
request or flush drains. It probes full GPU lineages in the scheduler
and reports retained host images only for prefixes absent on the GPU.
While a transfer is pending, frontends may see the previous snapshot.
The worker accepts one request at a time and may return 429. Clients
decide whether to retry.

The [two-replica GPU test](../tests/tier_routing.py) uses manual polling,
enables `--allow-gpu-cache-drop` to drop the GPU tier on one worker,
then flushes both tiers without updating one frontend. It checks replica
choice, actual hits or restores, response equality and eventual return
to sticky selection after reconciliation.

## Request ownership and failure

Use the [completion API](http.md) for JSON and SSE. Send cancellation to
the same frontend that accepted the request. Each dispatch gets a fresh
private worker ID so concurrent frontends may use the same external ID.
Closing the downstream connection closes the upstream request. Explicit
DELETE can return 404 before worker admission or after retirement.
The worker ID protects cancellation after translation. Use the
[attempt header](http.md) or unique external IDs to fence late cancellation
before it reaches the frontend.
There is one POST per dispatch, with redirects disabled. Transport failure
before headers returns a gateway error. An interrupted SSE response emits
an error and terminates without replay. A disconnected consumer may see
only the initial portion. There is no cross-frontend deduplication.

The HTTP, tokenizer, observation and polling code runs in Python. The
index process uses the Rattle policy and a trusted map and pipe adapter.
The HTTP integration is tested behaviorally. It does not establish
end-to-end formal verification, GPU performance or distributed consensus.

```sh
.venv/bin/python -m tests.routing ./sgl ./route
```

The test starts two worker and two frontend processes. It checks differing
local views, real scheduler hit counters after warm and stale routes, missed
updates, pressure, cancellation, disconnect and failure exclusion. A test
double then replaces one worker with a new incarnation, advertises a CPU
hit and truncates SSE to check failure without replay.

## Design references

[Dynamo's worker recovery tests](https://github.com/ai-dynamo/dynamo/blob/cd28951461be19b7e391188499ccd7318649d023/lib/router/state-sync/src/indexer/recovery/worker_query_state.rs)
motivate per-worker watermarks. With only one retained delta this adapter
repairs gaps by full snapshot.
[TokenSpeed's event reconciler](https://github.com/lightseekorg/tokenspeed/blob/618fe9d4fd13372fcd72357798655a75fcbf218d/tokenspeed-scheduler/csrc/scheduler/kv_event_reconciler.cpp)
samples residency before publication.
[SGLang's event recorder](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/mem_cache/events.py)
chains page identities through the parent. This implementation uses its
own hash format and restricts each group to a single model namespace.
