# Dynamo KV events

The completion worker can publish its reusable prompt pages to a local
[Dynamo standalone indexer](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/standalone-indexer.md).
The indexer computes overlap scores. A separate frontend must still register,
select and contact workers. The [local router](routing.md) can operate without
Dynamo. Both paths check the same Rattle scheduler for residency.

## Loopback example

On Linux with Python 3.11+ and a built scheduler, add the optional transport
packages to the worker environment. Only the consumer and integration test
need the [Dynamo runtime wheel](https://pypi.org/project/ai-dynamo-runtime/1.8.0/).
Use an isolated network namespace. Event messages contain raw prompt tokens,
and the upstream indexer's HTTP control port may listen on all interfaces.
Do not expose either channel to untrusted clients.

```sh
uv pip install --python .venv/bin/python 'pyzmq>=26' 'msgpack>=1.1' ai-dynamo-runtime==1.8.0
.venv/bin/python -m serving.http_server --binary ./sgl --model mock \
  --page-size 4 --port 8000 --kv-events tcp://127.0.0.1:5557
```

In a second terminal, start the released consumer. Use one endpoint per
worker, a unique numeric worker ID and matching model and page size.

```sh
.venv/bin/python -m dynamo.indexer --port 8090 --threads 1 \
  --block-size 4 --model-name mock --workers '1=tcp://127.0.0.1:5557' \
  --idempotent-stores
```

Submit a prompt, then query using its ASCII mock token IDs. After the
asynchronous update, `instances["1"].gpu` and `scores["1"]["0"]` should both
be 8 tokens. Changing the second page should leave 4 matching tokens.

```sh
curl -fsS http://127.0.0.1:8000/v1/completions \
  --json '{"prompt":"abcdefgh!","max_tokens":1}'
curl -fsS http://127.0.0.1:8090/query \
  --json '{"model_name":"mock","token_ids":[97,98,99,100,101,102,103,104,33]}'
```

The mock exercises scheduler behavior without GPU inference. With a real
model use the worker's tokenizer and the advertised model name. Keep
different model revisions, adapters and cache namespaces isolated. This
publisher covers one text model, DP rank 0 and the primary device tier.
The mock represents that same tier in memory. CPU offload, recurrent
checkpoints and generated suffixes have no independent feed here.

## Residency and recovery

The worker retains up to 64 recent submitted prompts and at most one pool
of full candidate pages, capped at 65,536 pages. Submitting a prompt only
adds a candidate. A 100 ms event-loop poll requests a `Driver.lookup` with
a trailing token so the last complete page can match. Only acknowledged,
rooted pages are advertised. This can undercount coverage when candidates
age out. A logits request must still leave its last token for computation.
The scheduler rechecks parent and token identity before each actual reuse.

In batch mode the event loop owns the driver. The
[single-request workers](http.md#optional-workers) defer probes while the
slot is busy, including the interval after logical cancellation and before
physical retirement. Each probe captures the bounded list of candidates
and runs on the same executor thread as the scheduler. A completed flush
advances the feed generation even when its HTTP client disconnects.
Publication discards a probe result superseded by such a reset. Test these
Python runtime behaviors with `.venv/bin/python -m tests.kv_observation`.
Continuous work can delay refresh until a poll finds the worker idle.

The optional Python adapter binds a loopback XPUB socket with the
[three-frame engine format](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/router/kv-router/tests/standalone_indexer_http.rs#L551-L595).
The topic is empty, the batch sequence is a big-endian u64 starting at
zero, and the MessagePack payload is `[timestamp, events, 0]`.
`BlockStored` carries full page tokens, the preceding external hash or
null at the root, and the same cumulative u64 page keys as the local router.
Dynamo [derives its own local hashes](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/router/kv-events/src/zmq_wire/convert.rs#L397-L420)
from the tokens. Use `/query` for these examples. `/query_by_hash` requires
Dynamo's local hashes. Removals use the original external keys, leaves first.

On subscription, successful flush and every five seconds the worker sends
`AllBlocksCleared` followed by a parent-first rebuild in the same batch.
Subscribers process events asynchronously and can see intermediate states.
This bounded stream has no replay server. After loss, convergence requires
stable state and a complete later snapshot. A disconnected or crashed
worker can leave stale scores until the owner unregisters it.

Before restarting the publisher, call `POST /unregister` for its old
`instance_id`, `model_name`, `routing_group` and `dp_rank`. Register the
new incarnation with a fresh ID, its endpoint, block size and
`idempotent_stores: true`. A surviving listener
[drops old sequence numbers before decoding the payload](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/router/kv-router/src/services/indexer/listener.rs#L481-L512),
including a reset at sequence zero. Never use an overlap score to authorize
reuse or as a substitute for worker health checks.

## Integration check

```sh
.venv/bin/python -m tests.kv_events --binary ./sgl
```

The test starts the released indexer and the HTTP mock worker with the
actual Rattle scheduler. It checks late subscription, fork overlap, observed
scheduler hits, pool replacement, flush, reconnect, worker restart and
cancellation of a queued prompt before any of its pages are written. A
loopback relay drops a flush batch, confirms stale overlap and forwards the
next snapshot to check recovery without another prompt.
