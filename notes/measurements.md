# Qwen3-0.6B measurements and CPU diagnostics

The current [single-L4 benchmark procedures](../docs/benchmark.md) cover
warm-prefix HTTP completions in aggregate serving mode. The controlled
[eight-token extraction](#eight-token-support-ticket-extraction)
used the Python device worker behind the checked host and Rust frontend.
The Rust executor pilot below has a separate build and workload. For
multi-GPU and multi-process reuse and cancellation checks, see the
[serving evidence](protocols.md#peer-and-split-reuse-checks).

## Native executor concurrency pilot

The [warm email cleanup pilot](../docs/benchmark.md#native-executor-concurrency-pilot)
compared the checked host, Rust frontend and Rust executor with SGLang
0.5.6.post2 on one L4. Both ran Qwen3-0.6B BF16 at `c1899de`. Every one
of 800 responses matched the expected text and output length. This includes
priming, warmup and repeated SGLang controls. Of 640 timed responses, 160
were Rattle, 160 were the paired baseline and 320 were control requests.

| Clients | Output tokens | SGLang req/s | Rattle req/s | Paired rate ratio | SGLang p95 ms | Rattle p95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 8.10 | 8.89 | 1.097 | 124.1 | 114.2 |
| 1 | 32 | 4.59 | 4.62 | 1.007 | 218.6 | 219.3 |
| 4 | 16 | 24.73 | 31.50 | 1.274 | 162.9 | 128.2 |
| 4 | 32 | 15.44 | 16.51 | 1.070 | 263.7 | 246.8 |

Each row shows medians across two comparison pairs, one per order.
Rates use complete HTTP responses per wall second. Each arm's p95 comes
from 20 timed requests. At four clients and 16 tokens the SGLang repeat
ratios were 0.859 and 1.001, outside the stability gate. No cell has
enough pairs for a confirmation interval. These are descriptive results.
The comparison excludes streaming, chat templates and input tokenization.

Each warm request reused 288 tokens and added at most 72 input tokens.
The host recorded 55,296 cache hits in tokens, 200 terminals, a peak batch
of four and no outstanding pins or commitments. The executor processed
4,816 rows, including cold prefill. SHA-256 prefixes were `6dd69cf69c09`
for the checked host, `cae296f1f751` for the frontend and `d9ffa4ca32a1`
for the executor.

Private receipts under `control/swarm10` include the rejected setup
`scale10A` (two tickets shared an unexpected page, zero forward rows),
the corrected tokenizer check `tokens10A`, smoke `scale10B` and full pilot
`scale10C`. An independent calculation checked the request hashes,
answers, reuse, timings and row totals against the retained reports.

## Eight-token support ticket extraction

**1.29× SGLang's single-client HTTP request rate** on a synthetic
[order-number extraction workload](../docs/benchmark.md#native-warm-prefix-completions).
Both engines returned the correct eight digits on all 768 different timed
messages. Each prompt had 424–436 tokens, including 384 cached tokens.
The client sent token IDs and read the complete, non-streamed reply.

| Eight output tokens | SGLang 0.5.6.post2 | Rattle | Paired Rattle/SGLang | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Requests/s | 12.58 | 16.25 | 1.293 | 1.279–1.307 |
| p50 latency, ms | 79.40 | 61.42 | 0.769 | 0.764–0.784 |
| p95 latency, ms | 80.81 | 63.62 | 0.790 | 0.762–0.796 |

This earlier comparison used the Python device worker. The native Rust
frontend, checked Rattle host and PyTorch plugin ran
alongside SGLang on one L4. Only one arm received requests at a time.
Each pair used the same prompts, generation settings and cache budget.
Absolute columns give medians over 12 arms per engine, each with 64
timed requests after four warmups. Rate uses summed HTTP time, excluding
between-request checks. Ratios are medians of paired ratios. The intervals
invert two-sided sign tests across pairs on this machine. The eight
SGLang/SGLang control pairs had median rate ratio 1.001. Comparison
medians were 1.298 with SGLang first and 1.292 with Rattle first.
All pairs counted. The [benchmark procedure](../docs/benchmark.md#native-warm-prefix-completions)
describes the output, cache and control checks for this warm structured
workload. Free-form chat, streaming, concurrent clients and split serving
require their own measurements.

The first extraction run (`retireExtract1`) stopped on a lost connection
at the first baseline request of pair `ab-05`. The connection had been
idle 8.71 s, longer than the [server's five-second keep-alive](https://github.com/sgl-project/sglang/blob/v0.5.6.post2/python/sglang/srt/entrypoints/http_server.py#L1440).
The independent pilot and confirmation (`retireExtract2`) opened a
connection per arm during warmup on both sides. Every timed call reused
it. Both workload files matched the first run byte for byte. There were
no request retries. The historical aggregate host and release frontend
SHA-256 digests were
`c0c026809f150f8867d0f7d31656c5b8044ba0cc120d5c9908a874d1e6fc693a`
and `2f7d73ce4d2a07d5b5272b4641eae8997a082f69969cad5c429d42f2cbcc7b75`.

### Isolated resource measurements

In a separate [four-launch comparison](../docs/benchmark.md#isolated-server-resources)
on the same workload, Rattle used **33.7% less guest CPU time per request**
and **5.5% less warm GPU memory**. Each server ran alone on the L4.
`retireResources3` used the historical binaries identified above, with
the same 4,096-token KV capacity. Each launch repeated the same 768
measured requests in twelve blocks. All 48 blocks passed the correctness,
prefix and accounting checks.

| Median per launch in execution order | SGLang | Rattle | Rattle | SGLang |
| --- | ---: | ---: | ---: | ---: |
| Guest CPU-ms per request | 98.75 | 64.84 | 64.53 | 96.25 |
| Warm device occupancy above floor, MiB | 2,802 | 2,647 | 2,647 | 2,802 |

The median of the two launch medians fell from 97.50 to 64.69 CPU-ms.
The reductions by order were 34.3% and 33.0%. CPU time includes all
long-lived server processes, including the Rust frontend, Rattle host
and PyTorch worker for Rattle. The trees stayed at thirteen processes
for SGLang and three for Rattle. The combined sampling overhead was at
most 3.58 ms per block. The device returned to its 4 MiB floor after
each launch. These are descriptive measurements on one machine.
They cannot isolate a cause or estimate peak memory or physical host RAM.

The first run (`retireResources1`) failed the host accounting check.
The SGLang process tree grew from five to thirteen processes during
the first block of its second launch. No CPU or physical RAM comparison
is drawn from it. Its device measurements were independent of that
counter failure. Warm occupancy above the floor was 2,801 vs 2,647 MiB.
The next run (`retireResources2`) allowed 20 seconds for each server to
settle. Its trees stayed stable, but the closing timestamp preceded the
final CPU scan, leaving its duration unknown. Its CPU evidence was
discarded. Warm device occupancy was 2,802 vs 2,647 MiB. The final
run enclosed both scans and retained the same settling period. Guest
memory mappings varied across restarts and can count shared pages
multiple times. No host RAM reduction is claimed.

## Native device worker

This historical comparison changed the now-retired device worker behind the Rattle token
server at `bf7a564`. Both workers use the same PyTorch and FlashInfer model
code with Qwen3-0.6B BF16 at `c1899de`. The native worker embeds the model
through PyO3. It handles the wire format, packing and CUDA events in Rust.
The test at that revision first ran the Python control alone,
then repeated it alongside a fresh native worker on one L4.

| Warm serial SSE | Python worker | Rust worker |
| --- | ---: | ---: |
| Correct eight-digit orders | 80/80 | 80/80 |
| Generated tokens/s | 138.42 | 140.32 |
| p95 time to first token, ms | 12.34 | 12.49 |
| p95 inter-token gap, ms | 7.50 | 7.29 |
| p95 request duration, ms | 59.90 | 59.08 |

Each arm generated 640 tokens in ten blocks of eight requests, with five
blocks per starting order. Only one client ran at once. Each request sent
424–435 IDs with 384 cached tokens. Throughput divides total output by
the sum of timed block durations, excluding priming. Latencies use the
client's SSE reads, including the terminal frame for request duration.
The native/Python throughput ratio ranged from 0.987 to 1.054 across
pairs. Treat this as comparable performance on one workload. This test
cannot isolate CPU overhead or establish a speedup over SGLang.

The [five-round checks](../docs/device.md#reproduce-the-checks) also
exercised concurrent waves, cancellation, rejected ID reuse and recovery.
Completed outputs matched the control token for token. Each cancelled
stream had to match a prefix of its recovery. HiCache performed 105 spills
and nine restores, including restoration after overwriting GPU slots.
Speculation accepted 209 of 342 proposals and cleared 138 token slots.
All three modes drained with zero pins, committed pages and
in-flight operations. A separate plugin raised an exception with a CUDA
copy pending. The worker fenced the stream, withheld the receipt and exited
with a failure. The first injection attempt finished its copy too early
and was inconclusive.

These runs used the checked Linux host with SHA-256 prefix `d6b72c12e05a`
and worker `cb7f644e03e4`, before changes specific to the NIXL adapter.
The comparison shares a numerical implementation, so it checks the
migration independently of model accuracy. The two-GPU handoff has
[separate evidence](../docs/disagg.md). The records are
`moon9GpuD/{compute,tier,spec}.json` and `moon9GpuB/inject.log`.
The private worklog is `2026/December/26/rattle-sgl-20261226-worklog.md`.

## One-token microbenchmark

The single-client next-token request rate was 4.38× SGLang's on
the [native benchmark](../docs/benchmark.md#native-warm-prefix-completions).
Every request supplied 513 prompt IDs. Both engines reused 512 and computed
the same next token, a colon following a shelf label. The rate is based
on the time to complete a whole HTTP request. It describes this narrow
workload. It does not predict concurrent chat throughput.

| One output token | SGLang 0.5.6.post2 | Rattle | Paired Rattle/SGLang | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Requests/s | 29.21 | 128.34 | 4.379 | 4.332–4.460 |
| p50 latency, ms | 34.08 | 7.59 | 0.223 | 0.220–0.226 |
| p95 latency, ms | 35.29 | 8.62 | 0.244 | 0.242–0.248 |

All eight SGLang/SGLang control pairs and all twelve comparison pairs
passed without exclusions. All 768 timed candidate replies matched their
paired baseline in text, prompt count, completion count and finish reason.
Every timed request reused its HTTP connection and had 512 cache hits.
The control rate ratio median was 0.997, range 0.988–1.042. Comparison
order medians were 4.345 with SGLang first and 4.449 with Rattle first.
Absolute values are medians across the twelve arms for each server.
Intervals invert a two-sided sign test on paired ratios.

The two servers ran sequential traffic on the same L4 under gVisor with
eight shared logical CPUs. SMT topology and clock isolation were unavailable.
Both servers used the same pinned Qwen checkpoint, FlashInfer, BF16 and
decode graphs. The Rattle worker handles a one-token suffix with its
decode path. SGLang records this as prefill and [rounds its logged token
budget to pages](https://github.com/sgl-project/sglang/blob/v0.5.6.post2/python/sglang/srt/managers/schedule_policy.py#L439-L452).
Its log of 16 new tokens does not establish that 16 tokens were forwarded.
We have no causal breakdown between CPU, GPU and scheduling costs.

The private run is `retireWarm1`, with checked host SHA-256
`c0c026809f150f8867d0f7d31656c5b8044ba0cc120d5c9908a874d1e6fc693a`
and stripped release frontend
`d4757b87f92f00e21d2d7a68868aa6d19f44160e212c5d488df961a02357b4d3`.

## Eight-token inventory continuation

**The longer comparison failed exact output validation.** In
`retireEight1` the first confirmation comparison disagreed on shelf 5
in the prime and all six timed repeats. Rattle returned “other” where
SGLang returned “empty”. Measurement stopped without a rate claim.

On a separate L4, `retireDiag1` replayed that exact 513-token prompt
with the same 128-token chunking. After the colon, the BF16 worker
tied “other” (ID 1008) and “empty” (ID 4287) at 15.1875. Replaying the
suffix with cached pages reproduced the entire logit vector exactly.
One full forward favored “empty” by 0.1875. Transformers eager recomputation
favored “empty” by 0.125 in BF16 and 0.079 in FP32 with the same weights.
This reproduces sensitivity to how the sequence is evaluated. The probe
did not measure SGLang's internal logits or identify a particular kernel.

## Earlier lookup and streaming results

With 1,024 cached
tokens and a 1,025-token query, the checked Rattle path took **20% less
time with one leaf and 29% less with 64 leaves** than SGLang 0.5.6.post2.
Misses were slower. The primary, equally weighted lookup mix took **11%
more time**. The earlier asyncio streaming runs failed their controls.

## Reply polling on a CPU mock

On a macOS checksum workload, the host drained up to eight ready replies
per turn instead of one. At eight clients, paired median host CPU time per
output fell 38.85% and wall time per output fell 7.35%. The single-client
ratios were 1.004 and 1.000. These are measurements of a Rust mirror of
`e7f35f3` with proof syntax removed. They measure host polling cost in
isolation from model execution and give no GPU throughput estimate.

The initial two-pair instrumentation check missed its single-client CPU
gate. After warmup, eight balanced instrumentation and eight A/A pairs
passed per concurrency. The eight-client A/A CPU ratios ranged from
0.980 to 1.020. Twelve balanced comparison pairs per concurrency
covered ten waves per arm and 128 outputs per request. All 276,480
scored outputs passed byte, ID, batch-size, terminal and drain checks.
CPU covers the host process lifetime. Wall time starts on blocker release
and ends at the last EOF. Both include blocker overhead. Eight-client
paired CPU ratios ranged from 0.588 to 0.717. The private receipts are
`control/swarm10/perf/run2/{tap,AA,AB}.json`.

## CPU lookup

The [paired lookup harness](../docs/radix.md) constructs the SGLang radix
key and gets the length of the returned CPU indices. Rattle receives a
packed copy of every query over a pipe, walks its page tree and returns
the matched length. Both sides start from Python lists. We compared
actual lookup operations, including differing index construction and
bookkeeping. There is no worker forward in this measurement.

| Cached leaves | Matched tokens | SGLang µs | Rattle µs | Paired Rattle/SGLang latency | 95% interval |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 12.26 | 46.32 | 3.826 | 3.728–3.972 |
| 1 | 768 | 47.85 | 47.46 | 0.993 | 0.977–1.021 |
| 1 | 1,024 | 60.20 | 48.31 | 0.804 | 0.790–0.810 |
| 64 | 0 | 13.41 | 46.63 | 3.448 | 3.346–3.522 |
| 64 | 768 | 55.37 | 48.37 | 0.873 | 0.835–0.880 |
| 64 | 1,024 | 68.02 | 49.10 | 0.711 | 0.693–0.723 |
| Equal mix | all | 43.01 | 48.11 | 1.109 | 1.095–1.128 |

There were 8 SGLang/SGLang control pairs and 12 SGLang/Rattle pairs
with balanced order, 512 lookups per cell per arm and 16-token pages.
The aggregate control ratios ranged from 0.996 to 1.036. Every query
matched the expected length. The full-hit direction held in both orders
and in all 12 pairs per leaf count. With 64 leaves the first 512 tokens
are common. All queries send the final token that must be recomputed.
The host exposed eight logical CPUs under gVisor. Frequency controls and
physical topology were unavailable.

An earlier two-pair transport pilot on the same executable within each
pair measured a packed/decimal latency ratio of 0.215. That check justified
packing the request payload. The Python driver in that experiment crossed
the pipe on every admission. The native host schedules requests in process.

## HTTP streaming

The [retired streaming harness](../docs/benchmark.md#earlier-streaming-comparison)
ran two resident servers on one NVIDIA L4, with requests sent to one at a
time. Both used BF16, greedy
generation, FlashInfer, decode graphs, 16-token pages, 8,192 KV slots and
eight concurrent clients. Rattle chunked each request at 512 tokens.
SGLang reported `chunked_prefill_size=2048` and the separate
`max_prefill_tokens=16384` limit. Rattle reserved output growth and
credited shared pinned pages. These policy differences are part of the
comparison.

Each schedule used 8 control pairs and 12 comparison pairs with 32 timed
requests per arm. Half the prompts belonged to two shared-prefix families.
Each arm warmed two waves of requests and flushed before timing. All 56
SGLang flushes succeeded. Rattle reported 2,784–6,720 reused tokens per
timed arm and no remaining pins. All **768** paired candidate responses
matched SGLang in rendered text and token counts. These checks compare
streamed responses, not hidden token identities.

| Prompt target / outputs | Metric | SGLang | Rattle | Paired ratio |
| --- | --- | ---: | ---: | ---: |
| 512 / 32 | Output tokens/s | 703.0 | 630.4 | 0.904 |
| 512 / 32 | p95 first visible text, ms | 137.7 | 113.7 | 0.834 |
| 512 / 32 | p95 time per subsequent token, ms | 9.39 | 11.24 | 1.195 |
| 256 / 8 | Output tokens/s | 488.0 | 537.3 | 1.103 |
| 256 / 8 | p95 first visible text, ms | 84.4 | 60.3 | 0.679 |
| 256 / 8 | p95 time per subsequent token, ms | 7.82 | 12.18 | 1.557 |

**These HTTP figures are descriptive.** The initial smoke had a 10-second
pause on a cached prefill. We added the second warmup wave symmetrically
before confirmation. Median control throughput was within 1% of unity,
but the primary control pair 00 had ratio 0.796 and the short control
pair 01 had ratio 1.819. Both fell outside the report's 0.80–1.20 control
range, and we kept both samples. Both workloads also missed the 10%
p95 latency guardrail for subsequent tokens. The source of the stalls is
unresolved.
The timings include HTTP, client parsing, queueing, model execution and
drain. They cannot isolate a CPU contribution to the observed latencies.

## Evidence and interpretation

For the earlier CPU lookup and HTTP streaming tables, absolute figures
are medians across comparison arms. Each ratio is the
median of ratios formed within pairs. CPU intervals invert a two-sided
sign test assuming independent paired effects. They are per comparison,
with no simultaneous coverage guarantee. The CPU improvement threshold
was an upper bound of 0.95. The HTTP threshold was a lower throughput
bound above 1.05 with matching text and no more than a 10% regression in
either p95 latency. We did not repeat confirmations to reach significance.

The [build record](scheduler.md) identifies the checked executable starting
with `89d67925`. Model snapshot and software versions are in the
[benchmark guide](../docs/benchmark.md). The CPU lookup mode is `radix-confirm`. The
asyncio runs used the [historical `confirm` schedule](https://github.com/PeaBrane/rattle-sgl/blob/a4d9fc72f70551fa2429c833fdcd6aebd93664be/bench/run.py#L92-L120).
The CPU and primary stream seeds are 43. The
short-generation seed is 44. The campaign artifact directories are
`packedText`, `radixConfirm/radix`, `streamConfirm/stream` and
`streamConfirm/streamShort`. Keep raw traces outside the repository.

## Evidence audit (2026-12-26 PT)

The SGLang prefill settings come from `streamConfirm/baseline.log` and the
paired ratios come from each workload's `summary.json`. Neither measured
`manifest.json` records the A/A control range. The private decision ledger
entry A1 and worklog entry at 23:43:54 UTC on December 26 record it before
confirmation. The median must be within 5% and each pair within 20%.

The SHA-256 hashes in `streamConfirm/inputs.json` identify the measured
Python sources. The four `bench/` and four `serving/` files match `a4d9fc7`
byte for byte. That revision matches 12 of the 14 recorded Python inputs.
The bundled `tests/adversarial.py` and the Modal launcher `tools/validate.py`
have no matching versions in the audited Git history. The host preflight
and measurement guard scripts were separate launcher inputs. At the audited
tip `97f77c0`, the benchmark client still matches the receipt, while the
HTTP server and launcher have changed since the measured run. The figures
above describe the recorded run against the earlier HTTP server.
