# Single-engine L4 comparisons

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
Set `BINARY` to the checked Linux host beside its matching `.verdict`.
The remote runner accepts an absolute path to the Linux benchmark
guards `host_preflight.sh` and `measure_guard.sh`. It uses one private L4.

```sh
cargo build --release --locked --manifest-path native/frontend/Cargo.toml
FRONTEND=native/frontend/target/release/rattle-dynamo
.venv/bin/python -B -m unittest tests.native_bench
modal run tools/validate.py --mode native --binary "$BINARY" \
  --frontend "$FRONTEND" --guards "$GUARDS" --out results/native
modal run tools/validate.py --mode native-eight --binary "$BINARY" \
  --frontend "$FRONTEND" --guards "$GUARDS" --out results/native-eight
modal run tools/validate.py --mode native-tickets --binary "$BINARY" \
  --frontend "$FRONTEND" --guards "$GUARDS" --out results/native-tickets
```

[The launcher](../bench/native_run.py) loads both servers with the same
model on one GPU. Both use TP1, BF16, greedy generation, a 4,096-token
cache, 16-token pages, eight running slots and 128-token chunks.
For an existing Linux CUDA host, place the binaries at `./sgl` and
`./front` and run `.venv/bin/python -m bench.native_run "$MODEL" 1`
or use `8` or `tickets` in a fresh working directory. Use the same Qwen3-0.6B snapshot
and SGLang 0.5.6.post2 as the remote runner.

The workload varies the last digit after a 512-token inventory prefix
and requests one or eight tokens. Each pair has a new prefix. Each arm
primes it with four requests. Every subsequent request must have exactly
512 tokens cached, verified by SGLang's cache report and Rattle's host
counter. The client checks completion length, prompt length, rendered
text, status, finish reason, connection reuse and host drain. All requests
in a pair have matching payloads in both arms. The first request can be
cold. Only the 64 requests after warmup count toward confirmation.

The separate `tickets` workload models a support inbox. Eight solved
examples precede each new message. Products, issues, ticket IDs and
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

Use the same checked binary, release frontend and ticket workload as the
timing run. The [resource launcher](../bench/resource_run.py) starts only
one engine at a time on the L4, in SGLang, Rattle, Rattle, SGLang order.
Both servers have 20 seconds after readiness for process startup. Each
launch gets all twelve confirmation workloads with the same warmups and
answer checks. Cache and terminal counters bracket a 64-request block.
There are no per-request metrics probes. Resource runs do not supply
the request-rate headline.

```sh
.venv/bin/python -B -m unittest tests.native_bench tests.engine_resources
modal run tools/validate.py --mode resources --binary "$BINARY" \
  --frontend "$FRONTEND" --guards "$GUARDS" --out results/resources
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

This procedure targets the asyncio server. The [Rust frontend](native.md)
is a separate configuration. Its first validation built a development
binary, used 256 pages and 128-token chunks, and allowed EOS. The earlier
comparison uses 512 pages, 512-token chunks on the Rattle side, and
suppresses EOS. The pinned Rust completion stream also omits the usage
event required by the harness. Do not reuse those latency ratios for it.

For a new comparison, match the page and generation budgets across arms
and validate identical prompt IDs, token counts and output before timing.
Keep the existing count check or supply an independent exact count. A
text delta can contain more than one token. Build the Rust frontend in
release mode, include A/A controls, and report per-request mean time per
output token separately from the distribution of individual token gaps.

Run SGLang and Rattle against the same local Qwen3 weights and tokenizer on one
L4, with distinct loopback ports. Keep both servers resident with enough GPU
memory for both engines and their KV pools. The runner sends traffic to one
server at a time. Start Rattle with `--ignore-eos` and use SGLang's
`--stream-interval 1`. Set both servers' `--served-model-name` to the model
directory name or a common alias. Both servers need the `POST /flush_cache`
endpoint and the OpenAI completions SSE usage extension.

Record the model snapshot, weight dtype, launch commands, server revisions and
versions, attention backends, graph and stream settings, and KV pool limits next
to the results. Capture Linux CPU placement and background load with the
`linux-bench` host preflight. Record driver version, GPU memory, clocks, and
GPU processes with `nvidia-smi`. Use the same CPU placement throughout. Keep
other traffic and unrelated GPU work out of the run.

Use the benchmark environment's Python, with `aiohttp` and `transformers`
already available. Run from the repository root with both servers ready.

```sh
MODEL=/absolute/path/to/local/model
python -m bench.compare \
  --base http://127.0.0.1:30000 --candidate http://127.0.0.1:30001 \
  --model "$MODEL" --out /tmp/rattle-l4-smoke
```

Supply `--model-name` if both servers use a shared alias different from the
model directory name. Use a new
output directory each time. The default smoke has one A/A pair and two A/B
pairs, 16 measured requests at concurrency 8, roughly 256 prompt tokens, and
16 output tokens per request. For a fresh confirmation, use `--mode confirm
--seed 43` and a new output directory. Confirmation defaults to eight A/A and
12 A/B pairs with 32 requests, concurrency 8, roughly 512 prompt tokens, and 32
output tokens. Fix any overrides and the decision thresholds before the run.

The Modal `confirm` mode runs that primary schedule, then a separate short
workload with seed 44, roughly 256 prompt tokens and 8 generated tokens.
Its results live in `streamShort`. It keeps the same servers resident and
uses a 90-second client timeout for both schedules. The command reports
failure if either schedule fails. `gpu-http.json` records the live prefix,
cancellation and health checks before SGLang starts.

## Workload and controls

Each pair replays the same ordered text prompts at a fixed closed-loop
concurrency. Half the prompts alternate between two shared prefix families.
The other half start with their own prefix. Each arm warms with a separate
prompt set of twice the concurrency to exercise prefix hits during warmup.
The client then flushes the prefix cache before
timing. Requests within the measured arm can reuse prefixes. Prompt structure
is authored. The usage data includes observed cache counts when the server
provides them. Request dispatch order is matched, and the arrival and batch
timing at the servers can differ. A candidate metrics snapshot after each
timed batch checks for pending work, leaked pins and missing cache hits.
Check the SGLang logs for cache-flush success and actual cached tokens.

The A/A control uses the SGLang endpoint for both arms and runs before A/B.
Confirmation balances forward and reverse arm orders within each phase with
the declared seed. Each completion requests greedy sampling, EOS ignoring,
and usage. The checks require SSE completion, a length finish, the exact local
prompt token count, the requested number of completion tokens, visible
streaming, and the target peak client concurrency. A failed warmup, cache
reset, or request stops the run and is recorded with its pair and arm. A/A text
divergence stops the comparison. A/B text divergence is recorded alongside the
timings and makes the command exit with a failure status. Text equality covers
the rendered stream. The API's usage counts supply token volumes and the trial
does not verify token IDs or floating-point logits.

## Measurement and interpretation

The primary metric is generated output tokens per second across the timed
request batch. The client uses a monotonic wall clock from batch launch to
drain. Request and stream parsing costs, queueing, and tail drain are included.
Warmup, cache reset, fixture creation, and result I/O are outside that window.
TTFT is the time from client dispatch to the first nonempty text delta. TPOT
divides the time from that delta to the terminal choice by the number of
reported output tokens after the first. Both are client-observed estimates and
include stream buffering. Their p50 and nearest-rank p95 are computed per arm.

Inspect completion counts, exact text equality, A/A spread and order effects,
and both servers' observed stream cadence before interpreting A/B. Review the
paired candidate/baseline throughput ratio and the p95 TTFT and TPOT ratios as
latency guardrails. Ratios are formed within pairs then summarized with their
median and exact sign-test interval when the sample size supports 95% coverage
under independent paired effects. Incomplete runs, uncontrolled drift, and
text mismatches leave timing evidence for diagnosis. Smoke is descriptive.
Trial order and each arm's absolute measurements are saved for checking drift
and carryover. Keep claims specific to the tested model, settings, workload,
and co-resident L4 setup.

The output directory holds `manifest.json` with the schedule, payload and local
model JSON digests, `workload.jsonl` with the full prompts and family labels,
`requests.jsonl` with warmup and timed SSE results, `trials.jsonl` with ordered
arms, cache reset responses and metrics, and `summary.json` with pair results
and planned versus completed counts.
