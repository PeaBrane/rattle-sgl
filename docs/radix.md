# CPU radix lookup benchmark

Compare the production SGLang v0.5.6.post2 `RadixCache.match_prefix` with
Rattle's `Pool.lookup`. The benchmark uses token IDs and cache index metadata.
The official SGLang environment must include the pinned release and PyTorch.
SGLang's simulation constructor creates the production radix implementation
with a CPU device and no KV allocator. [Pinned radix implementation](https://github.com/sgl-project/sglang/blob/v0.5.6.post2/python/sglang/srt/mem_cache/radix_cache.py#L252-L421)

Use the checked `sgl` build with the private `Q` prefix-lookup command. Run on
the Linux benchmark host, using the project's Python in the pinned SGLang
environment. Capture host preflight, build flags, and the repository revision
with the results. Choose an allowed CPU with a quiet SMT sibling and keep the
affinity fixed for both runs. The scheduler child inherits the same affinity.

```sh
taskset -c "$BENCH_CPU" python -m bench.radix --binary ./sgl --out /tmp/radix-pilot
taskset -c "$BENCH_CPU" python -m bench.radix --binary ./sgl --out /tmp/radix-confirm --confirm
```

Use a new output directory. The pilot uses two A/A and two A/B pairs with 128
lookups per case and arm. Confirmation uses eight A/A and 12 A/B pairs with 512
lookups per case and arm, and a fresh default seed. `--seed` selects a
reproducible custom seed. Within a pair, workload, fanout order, and case order
match. Each phase balances both arm orders, with SGLang used for both A/A arms.

The default Rattle transport sends a count and a little-endian array of
unsigned 32-bit token IDs, as in the live submission path. To isolate the
effect of packing tokens, pass `--compare-text` to replace SGLang with the
older decimal `L` command in the same binary. The corresponding Modal mode
is `radix-text`. That run only measures the change in transport.

## Inputs and checks

Both caches use 16-token pages. One fixture has a single cached path. The other
has 64 leaves that share the first 512 tokens and diverge on the following
page. Each cached key has 1,024 tokens. The measured queries all have 1,025
tokens and cover these matched lengths with equal weight.

| Case | Matched tokens | Construction |
| --- | ---: | --- |
| Full | 1,024 | Complete cached key followed by a token for the logits guard |
| Partial | 768 | First differing page starts after token 768 |
| Miss | 0 | First token differs from every cached key |

The lookup sweep covers every leaf in a seeded order. SGLang matches
`prompt[:-1]` to apply the same final-token rule as Rattle. Each arm starts
with an empty cache. SGLang inserts the keys directly and Rattle seeds the same
keys through submit, plan, and completion with a synthetic acknowledgement.
The harness checks occupancy, an empty-cache probe, a page-aligned query that
must leave the last page uncredited, and the match length of every warmup and
timed query. Warming each query before timing lets SGLang finish any radix
edge splits needed by a partial hit. The final-token control runs after timing
because it can also split an edge.

## Timing and claims

The primary metric is the mean monotonic wall-clock time per lookup across all
six equally weighted cases. The SGLang timed path constructs the radix key and
returns the length of the resulting indices. Rattle uses one real scheduler-pipe
round trip per request, including serialization of the full prompt, IPC, and
response parsing. Startup, cache population, warmup, and post-batch checks are
outside the measured interval.

Inspect A/A spread, arm order, and each fanout and hit case. A predeclared
meaningful improvement for the primary metric is at least a 5% reduction.
Use a complete confirmation with matching controls and an upper 95% paired
ratio bound at or below 0.95 before making that claim. The ratio is Rattle over
SGLang latency, formed per pair. The interval inverts the sign test for the
median paired ratio under independent paired effects. Treat the pilot and runs
with drift or failed controls as descriptive. Use the individual case results
to describe where the effect holds.

A supported result can describe CPU prefix lookup on the tested host, fanout,
prompt lengths, page size, and process boundary. Scheduler overhead for full
requests and end-to-end serving each require their own measurement.

`manifest.json` records public implementation and binary digests, environment,
seeds, and the schedule. `trials.jsonl` records measured lookup counts, case
times, and control results. `summary.json` gives the paired measurements,
absolute medians, ratio intervals, and planned and completed pair counts.
