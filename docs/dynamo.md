# Rattle as a Dynamo worker

For the standalone Rust server using Dynamo's frontend crates and OpenEngine
v1 gRPC, see [the native path](native.md). This page covers the separate
Dynamo runtime integration with KV event publishing.

The [sidecar](../serving/dynamo_sidecar.py) is a separate Python process implementing
[Dynamo 1.8.0's unified LLMEngine API](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/components/src/dynamo/common/backend/engine.py#L352-L379).
The stock Dynamo frontend owns the OpenAI endpoints, templates, tokenization,
detokenization, model discovery and routing. Each sidecar registers one aggregated
Rattle worker with one data-parallel rank. The [local router](routing.md) remains
an independent frontend. Choose one frontend per request.

The Python [HTTP server](http.md) drives the checked Rattle scheduler subprocess
and either the deterministic CPU mock or the Qwen3-0.6B CUDA executor. The HTTP
bridge, Dynamo runtime, tokenizer, model code and kernels are outside the Rattle
proofs. The stock SGLang sidecar expects [SGLang gRPC discovery and health
RPCs](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/backends/sglang/src/client.rs#L452-L494).
Use the Rattle module below for this worker.

The [GPU integration](../tools/dynamo_gpu.py) ran the real frontend, sidecar
and Qwen worker together on an L4. The [results](../notes/protocols.md)
separate worker hit counters from evidence of native event ingestion.
Treat KV subscribers as trusted clients. Store messages include token
IDs that can reveal prompt text.

## One-host check

Use Linux, Python 3.12, the [checked driver](build.md) at `$BINARY` and the repository's
virtual environment. The CPU path requires no weights or GPU. Keep all three
processes on a trusted host. The token API is opt-in, loopback-only and
unauthenticated. Dynamo system and transport ports also need network isolation.

```sh
uv pip install --python .venv/bin/python 'ai-dynamo==1.8.0' msgpack
.venv/bin/python tests/dynamo_sidecar.py --binary "$BINARY"
.venv/bin/python tests/dynamo_sidecar.py --binary "$BINARY" --kv-events
```

The [test](../tests/dynamo_sidecar.py) creates a local ASCII tokenizer and chat
template, isolates file discovery and starts the actual Dynamo frontend, sidecar
and server. It checks worker and frontend readiness, registration, JSON and SSE
completions, multi-turn chat, prompt and completion counts, prefix reuse, a rejected
sampling request, concurrent disconnect, page release, recovery and Dynamo block
gauges. The mock checks protocol and scheduler behavior only. With
`--kv-events` it also requires the native Dynamo subscriber to count accepted
store events. A single worker cannot establish routing preference across replicas.

On a CUDA host with the Qwen backend dependencies and local model files, add
`--model "$QWEN_DIR"` to run the same flow with real weights. The real path
checks the France completion against the direct server and the expected answer.
Use the same tokenizer and generation configuration throughout. The sidecar
checks the alias and vocabulary size, which cannot detect two different
tokenizers of equal size.

## Launch with a local Qwen3-0.6B directory

In each shell set `DYN_FILE_KV` to the same fresh private directory on the host.
Start the server first and wait for `GET /internal/info` to return 200. Run the
remaining processes in separate shells. Adjust the model and binary paths for
the host.

```sh
.venv/bin/python -m serving.http_server --binary "$BINARY" --model "$QWEN_DIR" \
  --served-model-name qwen3 --port 8100 --token-api

# Allow FlashInfer to finish compilation before starting active health checks.
curl -fsS http://127.0.0.1:8100/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3","prompt":"Warm up","max_tokens":2}'

DYN_SYSTEM_PORT=8081 DYN_HEALTH_CHECK_ENABLED=true \
  DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS='["generate"]' \
  .venv/bin/python -m serving.dynamo_sidecar --worker-url http://127.0.0.1:8100 \
    --model-name "$QWEN_DIR" --served-model-name qwen3 --namespace rattle

.venv/bin/python -m dynamo.frontend --namespace rattle --discovery-backend file \
  --http-host 127.0.0.1 --http-port 8000 --router-mode round-robin

curl -fsS http://127.0.0.1:8000/v1/models
curl -fsSN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3","messages":[{"role":"user","content":"Name the capital of France."}],"max_tokens":64,"temperature":0,"stream":true}'
```

The sidecar defaults to file discovery with TCP requests and responses and
ZeroMQ events. The frontend and sidecar share the same namespace. For the
optional KV path add `--kv-events tcp://127.0.0.1:5557` to **both** server and
sidecar commands and use `--router-mode kv` on the frontend. The server
publishes bounded observations of cached prompt pages. Events may be stale,
duplicated or missing. The scheduler always does its own prefix lookup.

## Alternative workers

To substitute a [single-request worker](http.md#optional-workers), add
`--batch-size 1 --execution "$mode" --controller "$CONTROLLERS/$mode"`
to the server command. Retain `--token-api` and the KV event options.
Dynamo sees one aggregated endpoint in each case. In `pd` mode, Rattle
coordinates prefill on GPU 0 and decode on GPU 1 behind that endpoint.
Dynamo does not select the two roles independently. The `hicache` path
keeps host copies private to the worker. The `spec` path sends only
committed target tokens. These modes reject simultaneous direct worker
requests with HTTP 429 and retain ownership through cancellation drain.

Use the private Modal runner with the checked scheduler, controllers
and adjacent verdict files. Each command provisions temporary GPU
compute. The default batch test still checks concurrent requests.

```sh
for mode in pd hicache spec
do
  modal run tools/dynamo_gpu.py --binary "$BINARY" --execution "$mode" \
    --controller "$CONTROLLERS/$mode" --out "results/dynamo-$mode" || exit 1
done
```

## Request and metric contracts

Use a single greedy text choice with a positive token limit. The sidecar falls
back to 16 generated tokens when no limit reaches it. It rejects nonzero
temperature, sampling penalties, logprobs, custom stops, guided decoding,
multimodal payloads and Dynamo-managed disaggregated handoffs. The server owns model EOS
handling. Keep the default EOS settings for Qwen. The mock generates to its
limit. A canary performs one real token request and contributes to worker counters.

The sidecar reads context length, page size, page count, batch size and
`max_num_batched_tokens` from `GET /internal/info`. The token count bounds the
input to a single forward. Batch mode multiplies the per-row chunk limit by
the batch size and caps the result at the KV pool capacity. `pd` uses one row
with the configured chunk size and `hicache` uses one row with a page-sized
chunk. In these modes the context limit also caps each row. `spec` verifies the
whole pending suffix and any draft in one forward. Both fit within the request
context limit because the draft uses the remaining output budget. Run the
sidecar and worker from a revision that supports this field.

The frontend must keep a Dynamo context ID unique until all abort
callbacks for that attempt are retired. An abort callback identifies
its target by that ID. The worker cannot fence reuse before translation.
The sidecar sends token IDs, a fresh attempt ID and the limit to
`POST /internal/generate`. The server streams newline-delimited JSON
containing incremental token IDs. The final frame includes a finish reason
and usage. A missing terminal or inconsistent usage fails the stream. A client
disconnect triggers worker cancellation by the private attempt ID. In-flight
page ownership lasts through forward completion even after logical cancellation.

The frontend serves `/v1/models` and `/health` on port 8000. The sidecar serves
its own health and Prometheus metrics on port 8081. It samples the server's
`/metrics` JSON every 200 ms and publishes [Dynamo snapshots](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/components/src/dynamo/common/backend/publisher.py#L39-L60).
In batch mode router load counts pinned pages. The single-slot adapters
report the last idle snapshot, where the pinned count is zero. This gauge
cannot indicate whether a serial worker is currently busy. The server
still enforces admission. Occupancy includes evictable cache pages and
equals (total − free) / total. In the CPU test these are mock pages. The
driver's cumulative reused-token count has no denominator, so the sidecar
omits hit rate. A failed sample leaves the previous gauge values in place.
