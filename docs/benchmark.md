# Single-engine L4 comparisons

These procedures measure the [Rust HTTP frontend](native.md), the checked
token host and one Qwen3-0.6B worker in aggregate serving mode. The
[measurement record](../notes/measurements.md) gives the results, binary
identities and failed controls. See the [serving evidence](../notes/protocols.md)
for split, tiered and multi-rank tests. The agent harness and public demos
have separate validation paths.

## Native executor concurrency pilot

Use the Linux checked host, frontend and guard scripts described below.
Set `DEVICE` to the [Linux release executor](device.md#qwen3-06b-on-linux).
All current Rattle benchmark arms use this Rust binary. The published
measurements predate removal of the Python model worker and the PyTorch
adapter in the Rust executor. A new run measures a different backend.

```sh
.venv/bin/python -B -m unittest tests.native_bench tests.scale
modal run tools/validate.py --mode native-scale-smoke --binary "$BINARY" \
  --frontend "$FRONTEND" --executor "$DEVICE" --guards "$GUARDS" --out results/scale-smoke
# Check executor.json and pilot/summary.json before the full pilot.
modal run tools/validate.py --mode native-scale --binary "$BINARY" \
  --frontend "$FRONTEND" --executor "$DEVICE" --guards "$GUARDS" --out results/scale
```

[Email cleanup](../bench/scale.py) asks for the original message without
quoted correspondence. The smoke test uses one client and 16 tokens.
The full pilot crosses one and four clients with 16 and 32 tokens. Each
cell runs two SGLang control pairs and two engine comparisons with both
orders. Each arm primes one prefix, warms four requests and times 20.
Each client reuses one connection. Throughput includes client gaps from
the first timed POST through the last body. Latency covers the full
response, with no per-token timing.

The warm suffix of every request must fit Rattle's 128-token row.
[SGLang shares its chunk budget across the batch](https://github.com/sgl-project/sglang/blob/v0.5.6.post2/python/sglang/srt/managers/schedule_policy.py#L439-L449).
The launcher sets that budget to 128 for smoke and 512 for the full
pilot. Cold prefill may differ. Prime time is excluded.

Check the expected answer text, paired outputs, actual token counts,
cache accounting, batch occupancy, Rust executor row count and final drain.
Require `validated: true` in `executor.json` and `correct: true` in
`pilot/summary.json`. Examine the SGLang repeat ratios for each cell.
A mismatch invalidates the comparison. Preserve the entire run including
its failed arms. The [recorded pilot](../notes/measurements.md#native-executor-concurrency-pilot)
has two comparison pairs per cell and supports descriptive results only.

## Native warm-prefix completions

[The native comparison](../bench/native.py) measures sequential
`POST /v1/completions` requests to the standalone Rust frontend and
SGLang. It includes HTTP handling, KV lookup, model execution and response
serialization. The client opens a fresh connection during each arm's
untimed warmup and keeps it for all timed requests in that arm.
It sends token IDs, so input tokenization
and chat templates are outside the measurement. There is no distributed
router. See [results and limits](../notes/measurements.md).

Build the release frontend on Linux and run the synthetic fixtures first.
Set `BINARY` to the checked Linux host beside its matching `.verdict` and
`DEVICE` to the Linux release executor.
The [Modal runner](../tools/validate.py) pins Qwen3-0.6B to revision
`c1899de289a04d12100db370d81485cdf75e47ca`. The measured SGLang
0.5.6.post2 image used Torch 2.9.1+cu129, FlashInfer 0.5.3 and
Transformers 4.57.1.
Set `GUARDS` to the directory containing the Linux benchmark scripts
`host_preflight.sh` and `measure_guard.sh`. These scripts were separate
launcher inputs and the Modal benchmark modes require both. Use a fresh
output directory. The runner uses one private L4 and writes `inputs.json`
and `receipt.json` alongside any returned results. Check the measured
workload's summary and controls as well as the launch receipt.

```sh
cargo build --release --locked --manifest-path native/frontend/Cargo.toml
FRONTEND=native/frontend/target/release/rattle-dynamo
.venv/bin/python -B -m unittest tests.native_bench
modal run tools/validate.py --mode native --binary "$BINARY" \
  --frontend "$FRONTEND" --executor "$DEVICE" --guards "$GUARDS" --out results/native
modal run tools/validate.py --mode native-eight --binary "$BINARY" \
  --frontend "$FRONTEND" --executor "$DEVICE" --guards "$GUARDS" --out results/native-eight
modal run tools/validate.py --mode native-tickets --binary "$BINARY" \
  --frontend "$FRONTEND" --executor "$DEVICE" --guards "$GUARDS" --out results/native-tickets
```

[The launcher](../bench/native_run.py) loads both servers with the same
model on one GPU. Both use TP1, BF16, greedy generation, a 4,096-token
cache, 16-token pages, eight running slots and 128-token chunks.
For an existing Linux CUDA host, put `sgl` and `front` in a fresh run
directory and set `REPO` and `MODEL` to the absolute checkout and model
paths. Use the same Qwen3-0.6B snapshot and SGLang 0.5.6.post2 as the
remote runner. From the run directory, use the following command with
`1`, `8` or `tickets` for the desired workload.

```sh
SGL_EXECUTOR="$DEVICE" PYTHONPATH="$REPO" \
    "$REPO/.venv/bin/python" -B -m bench.native_run "$MODEL" 1
```

The workload varies the last digit after a 512-token inventory prefix
and requests one or eight tokens. Each pair has a new prefix. Each arm
primes it with four requests. Every subsequent request must have exactly
512 tokens cached, verified by SGLang's cache report and Rattle's host
counter. The client checks completion length, prompt length, rendered
text, status, finish reason, connection reuse and host drain. All requests
in a pair have matching payloads in both arms. The first request can be
cold. Only the 64 requests after warmup count toward confirmation.

The separate [`tickets` workload](../notes/measurements.md#eight-token-support-ticket-extraction)
models a support inbox. Eight solved examples precede each new message.
Products, issues, ticket IDs and
order numbers vary. The client checks all eight generated digits against
the order number in that message. Both engines must hit exactly the
complete shared pages after priming. Pair prefixes are unique, with a
flush between the two SGLang control arms to avoid reusing the full
messages on the second pass. Every arm uses four untimed requests.
It tests structured extraction with a common prompt template.

The rate is the reciprocal mean of the nonoverlapping HTTP response times,
measured through the last response byte with `perf_counter_ns`. Counter
probes and assertions outside each POST are excluded on both sides.
This measures one closed-loop client and does not estimate peak capacity.
The schedule, inputs, versions, launch logs, per-request replies and raw
timings stay in the run directory.

The pilot runs two control and two comparison pairs with 20 timed requests
per arm. Proceed on correct responses, control ratios within 20% and median
comparison rate ratio above 1.05. Fresh confirmation uses eight controls
and twelve comparisons, with equal counts in both orders. Any failed
request or output mismatch invalidates the comparison. Require every
control within 20%, control median within 5%, and control median for each
order within 10%. Both comparison orders must favor Rattle, the 95% lower
bound for the median paired rate ratio must exceed 1.05, and the median
paired p95 latency ratio must be at most 1.05. All pairs count.

## Isolated server resources

Use the same checked binary, release frontend, executor and ticket
workload as the timing run. The [resource launcher](../bench/resource_run.py) starts only
one engine at a time on the L4, in SGLang, Rattle, Rattle, SGLang order.
Both servers have 20 seconds after readiness for process startup. Each
launch gets all twelve confirmation workloads with the same warmups and
answer checks. Cache and terminal counters bracket a 64-request block.
There are no per-request metrics probes. Resource runs do not supply
the request-rate headline.

```sh
.venv/bin/python -B -m unittest tests.native_bench tests.engine_resources
modal run tools/validate.py --mode resources --binary "$BINARY" \
  --frontend "$FRONTEND" --executor "$DEVICE" --guards "$GUARDS" --out results/resources
.venv/bin/python -B -m bench.resource_summary results/resources results/native-tickets
```

The [analyzer](../bench/resource_summary.py) checks the original prompt
hashes, answers and engine binaries. It reports medians over twelve
blocks per launch. A reduction must be at least 5% in both orders, with
the larger repeat median no more than 10% above the smaller per engine.
These are descriptive controls on one machine.

- Guest CPU time sums user and system ticks for long-lived server
  processes including descendants. The client and launcher are outside
  the trees. Calibration checks sleeping, a busy secondary thread and a
  child. A tree change, missing counter or CPU sample interval over 50 ms
  longer than the workload invalidates the comparison. A process born
  and reaped between snapshots is invisible.
- Memory snapshots are taken outside the CPU interval. Summed RSS can
  double count. Guest PSS and private mappings can also misstate physical
  RAM on virtualized hosts, even if the touched-allocation check passes.
  Treat them as diagnostics.
- GPU memory measures device-wide used framebuffer after each block
  minus the pre-launch reading. The device must return to within 16 MiB
  of the initial floor after each shutdown. It does not measure peak
  usage, live tensor bytes or maximum context capacity.

## Earlier streaming comparison

The retired asyncio server used `http`, `smoke` and `confirm`. Both
[streaming comparisons](../notes/measurements.md#http-streaming) failed
their controls. The [archived commands](https://github.com/PeaBrane/rattle-sgl/blob/a4d9fc72f70551fa2429c833fdcd6aebd93664be/docs/benchmark.md)
and [client](https://github.com/PeaBrane/rattle-sgl/blob/a4d9fc72f70551fa2429c833fdcd6aebd93664be/bench/compare.py)
record the earlier procedure. The [evidence audit](../notes/measurements.md#evidence-audit-2026-12-26-pt)
identifies the launcher inputs that differ from that revision.

The old client required a cache flush, an SSE usage event and the
asyncio server's scheduler counters. A new streaming comparison through
the [Rust frontend](native.md) needs independent checks for the prompt
IDs, number of generated tokens, output and cache state. A text delta
can contain multiple tokens. Measure individual token gaps separately
from mean time per output token.
