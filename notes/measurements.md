# Qwen3-0.6B measurements on a single L4

The strongest result is specific to CPU prefix lookup. With 1,024 cached
tokens and a 1,025-token query, the checked Rattle path took **20% less
time with one leaf and 29% less with 64 leaves** than SGLang 0.5.6.post2.
Misses were slower. The primary, equally weighted lookup mix took **11%
more time**. We have no validated end-to-end speedup claim.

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
packing the live request payload. The checked scheduler still crosses the
pipe on every admission. The fixed cost of a miss deserves further study.

## HTTP streaming

The [streaming harness](../docs/benchmark.md) ran two resident servers on
one NVIDIA L4, with requests sent to one at a time. Both used BF16, greedy
generation, FlashInfer, decode graphs, 16-token pages, 8,192 KV slots and
eight concurrent clients. Rattle chunks each request at 512 tokens.
SGLang reported `chunked_prefill_size=2048` and the separate
`max_prefill_tokens=16384` limit. Rattle reserves output growth and
credits shared pinned pages. These policy differences are part of the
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

Absolute figures are medians across comparison arms. Each ratio is the
median of ratios formed within pairs. CPU intervals invert a two-sided
sign test assuming independent paired effects. They are per comparison,
with no simultaneous coverage guarantee. The CPU improvement threshold
was an upper bound of 0.95. The HTTP threshold was a lower throughput
bound above 1.05 with matching text and no more than a 10% regression in
either p95 latency. We did not repeat confirmations to reach significance.

The [build record](scheduler.md) identifies the checked executable starting
with `89d67925`. Model snapshot and software versions are in the
[README](../README.md). Use Modal modes `radix-confirm` and `confirm` with
the pinned executable. The CPU and primary stream seeds are 43. The
short-generation seed is 44. The campaign artifact directories are
`packedText`, `radixConfirm/radix`, `streamConfirm/stream` and
`streamConfirm/streamShort`. Keep raw traces outside the repository.
The private worklog is `2026/December/26/rattle-sgl-20261226-worklog.md`.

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
