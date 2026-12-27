# Local completion server

Run the server from the repository root with the compiled `sgl` scheduler and a Python environment with aiohttp 3.9 or later. Mock mode uses the same scheduler and an ASCII tokenizer. It needs no GPU or model files.

```sh
.venv/bin/python -m serving.http_server \
  --binary /path/to/sgl --model mock --port 8000 \
  --num-pages 256 --page-size 16 --batch-size 8 --chunk-size 128
```

On a CUDA machine with the Qwen backend dependencies, give `--model` the local Qwen3-0.6B BF16 model directory. The tokenizer loads from that directory. The API model name defaults to the directory basename. Set `--served-model-name` to override it. `--ignore-eos` makes the server generate to `max_tokens` for benchmarks. Mock mode always generates to `max_tokens`.

The server binds to `127.0.0.1`. It is intended for trusted local clients and has no authentication.

## Optional workers

The default `--execution batch` path owns the scheduler on the event loop.
To run an alternative, build its [checked controller](build.md). Use one
mode at a time on a CUDA host with local Qwen3-0.6B weights.

```sh
mode=hicache
.venv/bin/python -m serving.http_server --binary "$BINARY" --model "$MODEL_DIR" \
  --execution "$mode" --controller "$CONTROLLERS/$mode" --batch-size 1
```

| Mode | Resources | Operation |
| --- | --- | --- |
| [pd](disagg.md) | Two GPUs on one host | GPU 0 owns prefill and GPU 1 runs decode after handoff |
| [hicache](hicache.md) | One GPU and pinned host RAM | One-page chunks with `--cpu-pages` host slots |
| [spec](speculative.md) | One GPU and one extra private page | Greedy n-gram drafts with verified commit and rollback |

These modes keep the scheduler and GPU work on one executor thread.
Admission during an active turn or drain returns 429. Cancellation stops
publication while the worker retains its slot through retirement. Driver
and execution statistics describe the last idle state. Enable `--chat`
for [Chat Completions](chat.md). With HiCache, opt in to
`--allow-gpu-cache-drop` to enable `POST /internal/drop_gpu`, which
clears GPU residency while idle and leaves the host tier intact.
Use [local routing](routing.md#live-host-pages) for CPU residency hints.

## Completions

`POST /v1/completions` accepts one nonempty text prompt or a flat array of token IDs. Text is tokenized without inserting special tokens. `max_tokens` defaults to 16 and must be a positive integer. Generation is greedy and `temperature`, when supplied, must be zero. The prompt plus `max_tokens - 1` must fit both the KV pool and the model context. An optional `model` or `ignore_eos` must match the server settings.

```sh
curl -sS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The answer is","max_tokens":8}'
```

Set `stream` to `true` for server-sent events. Every text event carries a `choices[0].text` delta. The terminal choice reports `length`, `stop`, or `cancelled`, followed by `data: [DONE]`. With `stream_options.include_usage` set to `true`, the server sends a usage event with empty `choices` before `[DONE]`. JSON completions always report prompt and completion token counts.

```sh
curl -sS -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":[65,66,67],"max_tokens":8,"stream":true,"stream_options":{"include_usage":true},"request_id":"demo"}'
```

`DELETE /v1/completions/{id}` cancels an active request. Set `request_id` to cancel before the first output event, or read the generated ID from the `X-Request-ID` stream header. IDs can contain 1 to 64 ASCII letters, digits, underscores, or hyphens. Closing the client connection also cancels an active request. Cancellation of an in-flight forward retains its pages until the scheduler receives the worker completion.

Use fresh IDs for every attempt. If a caller reuses an external ID, send
a fresh `X-Rattle-Attempt` header with the same character and length rules
on each POST. Repeat that attempt value on its DELETE. A missing or mismatched
value for a protected request returns 404. The rule also covers the Chat
Completions route and the mini-router. Unversioned requests with a reused
ID cannot distinguish a delayed DELETE intended for an earlier owner.

On cancellation the HTTP service discards queued tokens. A network write
already in progress can finish. In the single-slot speculative worker,
DELETE also waits for the worker to settle any outstanding round before
returning success. An in-flight device operation can delay that response.
Disconnecting the DELETE client does not cancel the worker's cleanup.

The API returns `400` for invalid or unsupported fields, `409` for an already active request ID, `413` when the body exceeds 1 MiB, and `429` when the queue is full. Cancellation of a request that has already finished returns `404`.

## Health and cache control

- `GET /health` reports readiness and returns `503` after a scheduler or worker failure.
- `GET /metrics` returns JSON counters and scheduler statistics, including page occupancy and prefix hits. Health and metrics remain available while the worker runs a forward.
- `POST /flush_cache` clears cached prefixes while idle. It returns `409` if work is active.

The batch worker runs one forward at a time. The event loop can accept requests or cancellations during a forward. For Qwen, streaming decodes the generated prefix at each token so incomplete UTF-8 bytes can carry over to the next event. A cancelled stream ends with an empty text delta and discards withheld bytes. A cancelled JSON request returns empty text. Both still count generated tokens in usage.

## Smoke test

```sh
.venv/bin/python -m tests.http_smoke --binary /path/to/sgl
```

The test launches mock mode on a temporary loopback port, checks JSON and streamed completions, cancels queued and in-flight requests, closes a stream early, verifies concurrent batching, and exercises prefix reuse and flush.
