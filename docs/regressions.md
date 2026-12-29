# Scheduler regression tests

Run the checked executable from the repository root in the project's Python environment.
The fake worker uses only the standard library. It needs no model weights or GPU.

```sh
timeout 120s .venv/bin/python -B -m tests.adversarial --binary "$BINARY"
timeout 120s .venv/bin/python -B -m tests.adversarial --binary "$BINARY" --seed 17 --seeds 1
timeout 120s .venv/bin/python -B -m tests.adversarial --binary "$BINARY" --fork-matrix --seeds 0
```

Set `BINARY` to the path of the scheduler executable. The first command runs seven groups
of fixed cases. It then replays seeds 0 through 31 under both FIFO and
single-bypass admission.
The second replays the fixed histories and seed 17. The third adds 432
bounded histories. They cover all triples from three prompts, two pool
sizes, two arrival times around first-page publication and four cancellation
patterns. Each includes a third arrival during a forward and a stale
completion. The token IDs exercise zero, newline bytes and the largest
unsigned 32-bit ID. The [checked CI job](build.md) includes this matrix.
Use `--seeds 0` for the fixed cases alone. On a failure, keep stderr with the executable
revision and command. It includes the case, pool dimensions, submissions, cancellations,
rows, results and pool snapshots up to the failing check. The outer timeout bounds an
unresponsive process on Linux. A timeout alone cannot diagnose a scheduler deadlock.

## What the worker checks

[The harness](../tests/adversarial.py) drives the serving protocol. Each simulated KV
cell stores the whole causal token sequence through that position. Before a batch writes
anything, the worker checks every read against the logical prompt and prior outputs.
A page with any pending write must be private, even for identical prompts. Completed
full pages can be read by several rows. For each batch the harness adds the number
of distinct pages in use to the private pages still needed through each request's
last decode input. That total must fit the pool and match the scheduler's commitment.
The worker returns a deterministic function of
the context so that running a workload serially and changing the batch or chunk size
must produce the same output per request. Intermediate prefill results must stay silent.

The progress checks assume the caller keeps planning and returns every batch result.
On each plan, outstanding work must produce a nonempty batch. Every continuing
request must advance from its previous end. At submission, each request gets a deadline
in completed rounds. Its allowance is its own prompt length plus output limit minus one,
plus the remaining input positions of all older requests. The last output needs no
additional forward pass. Even serial execution at one input per round suffices under
FIFO. Cancellation, cache hits and parallel execution can only reduce the work ahead.
Under FIFO, later arrivals never extend the deadline. A permitted bypass
adds only the admitted successor’s remaining work. The driver checks
the waiting head’s debit separately. Run
`.venv/bin/python -B -m tests.backfill --binary "$BINARY"` to compare
FIFO, single bypass and [metered backfill](pressure.md) on the same
pressure cases. A request that misses its deadline fails the trial
even if peers keep completing. Every trial drains and checks for stranded pins,
unaccounted pages, leftover requests and disagreement about reused token counts.

## Cases and reference points

The cases adapt behaviors from SGLang revision
[`f40cdd99`](https://github.com/sgl-project/sglang/tree/f40cdd99eb14733b0b65590749e1bb29c13fdd84).
They do not run SGLang or compare its precise batch order.

| Case | Trigger and expected observation |
| --- | --- |
| `chunk_boundaries` | Prompts straddle a four-token chunk and twice that size, with three-token pages. Compare a serial run with chunks of four and one. A decode and two partial prefills must share a batch. |
| `pressure` | Reject a request one token too large. Make an exact-fit request wait behind a smaller one while new one-page requests arrive every round. The oldest waiter must run as soon as the pool allows. Test the one-token capacity floor and check when queued and in-flight cancellations free a slot at the 128-request limit. |
| `cancellation` | Cancel before and after dispatch at each of three prefill and two decode steps. Cancel the queued peer too. Check duplicate refusal, suppression of late output, pin retention through completion and a replacement consuming the entire pool. Replay a previous ticket while the cancelled write is outstanding and check that it changes no counters. |
| `eos_boundary` | Return EOS token 99 on both one-token chunks of prompt `[7, 8]`. The first result must be silent. The second must stop the request with no output and no pinned pages. |
| `id_reuse` | Retire a request, reuse its ID and replay the old ticket while the new row is in flight. Expect a stale event, unchanged pool and request counters, and a successful current completion. |
| `prefix_pressure` | Charge dormant hits against capacity. Reuse the first chunk of an active writer after successful completion and keep it private on cancellation. Recompute the last prompt token on an aligned hit. Two three-page siblings must run together in a four-page pool by sharing two pinned pages. Cancel one, force eviction of the whole prefix, then revisit it cold. |
| `cold_writers` | Two identical cold prompts need separate writable pages. A later prompt diverging within page two can reuse only page one. |
| `explore` | Each seed varies pool size, page size, batch and chunk limits. Run 48 rounds with bursts, repeated prefixes, exact-fit requests and cancellation on either side of dispatch, then drain. |

The [chunked prefill scripts](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/test/registered/chunked_prefill/test_scripted_core_1gpu.py#L45-L149)
exercise boundary offsets, lifecycle aborts and a single requested output.
The [runtime scripts](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/test/registered/scripted_runtime/test_scripted_runtime_core.py#L613-L686)
exercise eviction, warmup and pool pressure. SGLang explicitly guards against
[deferring a request that cannot fit an empty batch](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/managers/scheduler_components/prefill_admission.py#L676-L687),
[rounding a short chunk down to zero](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/managers/scheduler_components/prefill_admission.py#L927-L942)
and [retracting forever below the capacity floor](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/mem_cache/kv/sizing.py#L16-L33).
[AISim scheduler tests](https://github.com/ai-dynamo/aisim/blob/949b38b8f17999ed6500f7d28f9a3559e76ec530/crates/core/src/engine/scheduler/sglang/tests.rs#L7670-L7795)
also motivated the reservation pressure cases.

The pressure case sends two requests to Rattle through `Driver.submit` with a six-token
pool. A seven-token prompt cannot fit. A two-token prompt with six requested outputs
also needs seven positions. Both must be rejected before either can block the queue.
The exact-fit request then has to finish while new work arrives.

Here the scheduler reserves capacity through the last required decode input.
FIFO can leave a slot idle while the oldest waiter needs more pages. That tradeoff
keeps new work from perpetually bypassing an older request. There is no host
offload or retraction in these histories. SGLang's
[anchor pin cap](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/mem_cache/buffer_mode/pipeline.py#L1577-L1596)
illustrates a separate hazard where draining transfers cannot free enough capacity
for a single pin. The tests cannot establish progress for a failed worker, transfer
waits or arbitrary histories. They check scheduling
and physical page references, with model numerics and throughput measured separately.
