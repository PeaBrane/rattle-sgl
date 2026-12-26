# Local completion server

Run the server from the repository root with the compiled `sgl` scheduler and a Python environment with aiohttp 3.9 or later. Mock mode uses the same scheduler and an ASCII tokenizer. It needs no GPU or model files.

```sh
.venv/bin/python -m serving.http_server \
  --binary /path/to/sgl --model mock --port 8000 \
  --num-pages 256 --page-size 16 --batch-size 8 --chunk-size 128
```

On a CUDA machine with the Qwen backend dependencies, give `--model` the local Qwen3-0.6B BF16 model directory. The tokenizer loads from that directory. The API model name defaults to the directory basename. Set `--served-model-name` to override it. `--ignore-eos` makes the server generate to `max_tokens` for benchmarks. Mock mode always generates to `max_tokens`.

The server binds to `127.0.0.1`. It is intended for trusted local clients and has no authentication.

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

The API returns `400` for invalid or unsupported fields, `409` for an already active request ID, `413` when the body exceeds 1 MiB, and `429` when the queue is full. Cancellation of a request that has already finished returns `404`.

## Health and cache control

- `GET /health` reports readiness and returns `503` after a scheduler or worker failure.
- `GET /metrics` returns JSON counters and scheduler statistics, including page occupancy and prefix hits. Health and metrics remain available while the worker runs a forward.
- `POST /flush_cache` clears cached prefixes while idle. It returns `409` if work is active.

The worker runs one forward at a time. The event loop owns the scheduler and can accept requests or cancellations during a forward. For Qwen, streaming decodes the generated prefix at each token so incomplete UTF-8 bytes can carry over to the next event.

## Smoke test

```sh
.venv/bin/python -m tests.http_smoke --binary /path/to/sgl
```

The test launches mock mode on a temporary loopback port, checks JSON and streamed completions, cancels queued and in-flight requests, closes a stream early, verifies concurrent batching, and exercises prefix reuse and flush.
