# Greedy speculative decoding on Qwen3-0.6B

[The decoder](../serving/speculative.py) serves one sequence at a time on
one GPU. It reuses the [Qwen executor](../serving/qwen.py), the existing
[page scheduler](../src/main.rt) and a separate
[Rattle transaction controller](../protocols/spec/src/transaction.rt).
The scheduler now [checks the acceptance count and settles the whole
round](../src/spec_batch.rt) with one destination grant and one cleanup
acknowledgement. The [HTTP backend](../serving/spec_backend.py) is opt-in.
The public demo is unchanged.

## Replay without a GPU

Use the [checked scheduler and verifier](build.md) built together from this
revision. An older scheduler lacks the speculative commands. With the two
executables named `./sgl` and `./spec`, run the [scheduler
replay](../tests/spec_batch.py) and standalone verifier replay.

```bash
.venv/bin/python -B -m tests.spec_batch ./sgl ./spec
.venv/bin/python -B -m protocols.spec.replay ./spec
```

The first replay covers all 682 pairs of binary drafts of length zero
through four and target vectors one token longer. It permutes a stop,
receipt, duplicate, busy and stale notification in 120 orders. It checks
prefix visibility and reservations, rejects an ordinary completion during
a speculative round, rejects malformed prefix witnesses and partial
cleanups, and exercises a full 256-token acceptance with 128 new pages.
These tests supply simulated completion receipts. Physical KV correctness
requires the GPU check below.

## Run the GPU check

Use a local BF16 Qwen3-0.6B checkpoint and the serving environment with
PyTorch, FlashInfer, safetensors and Transformers. Supply the [scheduler
binary](build.md) as `./sgl` and the checked executable built from
[`protocols/spec`](../protocols/spec) as `./spec`. Both targets produce a
file named `sgl`, so keep the two builds separate.

```bash
python -m tests.speculative "$MODEL_DIR" ./sgl ./spec
```

[The regression](../tests/speculative.py) first generates 18 IDs with the
ordinary one-token greedy path. It requires exact ID parity on the same
repeating weekday prompt with automatic n-gram proposals. Three 16-token
pages hold the 31 prompt tokens and 17 subsequent inputs. The last sampled
ID needs no KV slot. A fourth physical page belongs only to the verifier.

Separate trials use the greedy IDs and deliberate substitutions to force
zero, partial and full acceptance. They inspect all 28 layers' K and V
tensors across a page boundary, including clearing rejected slots, moving
accepted slots and preserving the committed prefix through cancellation.
They replay an old completion while a newer ticket owns the pages, reject
a modified live result, check pin counts and prefix reuse, and exercise
output limits of one and three. A stop injected after page promotion checks
that the scratch and destination tensors both drain without publishing a
prefix. A real greedy ID is designated as a stop
token to force both proposed and unexpected stops. This test does not
depend on the model spontaneously terminating. The final JSON reports
per-round acceptance for automatic proposals separately from forced cases.

On one L4, `comboSpec2` matched all 18 greedy IDs with the combined
host. The automatic rounds accepted 4, 4, 4 and 2 draft tokens. Forced
rounds accepted 0, 2 and 4. The late stop after promotion passed. The
separate HTTP test streamed 18 chunks and recovered from both DELETE
and disconnect. Of eight requests, six finished and two were cancelled,
leaving zero pins and commitments. This workload tests correctness on
a repetitive prompt. It supplies no speed estimate.

## Use the decoder

```python
from serving.qwen import Qwen
from serving.speculative import open_decoder

model = Qwen(model_dir, num_pages=129, page_size=16)
with open_decoder(model, "./sgl", "./spec", width=4) as decoder:
    decoder.start(prompt_ids, limit=64, eos=stop_ids)
    while decoder.remaining:
        trial = decoder.stage()
        if cancellation_requested():
            decoder.cancel(trial.ticket)
        result = decoder.finish(trial)
        if result is not None:
            send_committed_ids(result.tokens)
```

Use a dedicated executor. Calls must be serialized. The caller supplies
valid vocabulary IDs, the model's stop IDs and an input plus output budget
that fits the model and the scheduler pool. The scheduler plans the
entire uncached prompt suffix in a single row. Only `Result.tokens` can
be sent to a client. A trial contains tentative target predictions.

1. The default proposer searches the previous 512 positions for the
   longest suffix match of up to eight tokens. The launch is capped at
   the minimum of the configured width and the remaining budget minus
   one. The first proposed stop and its suffix are excluded.
2. For a nonempty draft, Qwen runs one causal paged forward over the
   pending input and draft. Projecting the last pending position and
   every draft position gives all greedy predictions, including the
   bonus. Empty drafts take the ordinary single-result path.
3. After GPU synchronization, the verifier consumes its live ticket.
   A match of length A retains the old KV base plus the pending span plus
   A. The scheduler checks the match against its stored draft, the
   target predictions, and the first mismatch if present. It checks the
   claimed retained extent against its issued row and remaining budget.
4. The scheduler allocates the accepted span's destination pages in one
   grant, keeping them pinned and invisible. The host zeros rejected slots,
   moves the accepted scratch spans to the assigned pages and clears their
   sources. The original page list stays immutable across these copies.
   The worker synchronizes the stream once for this group of operations.
5. The matching cleanup receipt makes the entire accepted prefix eligible
   for publication. The scheduler appends one correction or bonus unless it
   is EOS, publishes complete KV pages only up to the retained extent and
   returns committed IDs. A continuing row has exactly one pending input,
   the correction or bonus. Neither an early receipt nor a stale or
   duplicate receipt releases pages.
6. Cancellation before the grant clears the whole provisional range.
   A cancellation observed after promotion additionally clears the private
   pending suffix and promoted destinations, then synchronizes again. The
   scheduler requires a receipt covering the original base through the
   provisional end. It retires without publishing any of this round's KV
   or output. Earlier committed pages remain eligible for reuse.

## Private scheduler commands

The [single-slot pipe](../src/spec_pipe.rt) and [adapter](../protocols/spec/adapter.py)
use three scheduler exchanges per speculative round, independent of acceptance.
The ordinary submit, request cancellation, lookup and metrics commands still
apply. The verifier keeps its own begin, completion and cancellation protocol.

| Command | Success | Refusal |
| --- | --- | --- |
| `SP rid n draft... eos...` | Ordinary one-row plan, binding the first n IDs as the draft and remaining IDs as stops | `0` |
| `SG rid launch accepted keep target...` | Fresh grant ticket, count and all additional destination page IDs | `0` |
| `SA rid launch grant quiet cleared_from cleared_until` | Status, remaining budget and only the committed IDs | `5` |

For a cancelled launch send no target IDs, zero accepted and the old base
as keep. Send `quiet=1` only after all staged writes, copies and scrubs
are complete. The cleanup interval is half open. The normal start is
the retained KV extent, the cancelled start is the original base, and the
end is always the original issued extent plus draft length. Acknowledgement
status 1 means continue, 2 length, 3 cancelled and 4 EOS. The ordinary
`P` and `D` commands cannot bypass an outstanding speculative grant or
launch. The worker discards the session on an unexpected refusal. There
is no retry after an ambiguous transport failure.

## Serve one HTTP request at a time

`Backend(decoder)` adapts the decoder to the same token events as the
ordinary scheduler. Configure `decoder.driver.eos` before constructing it.
The HTTP frontend must validate IDs and limit the prompt plus all but
the last output token to the smaller of `model.max_context` and
`decoder.driver.capacity`. The latter excludes scratch pages.

Construct the backend and run the blocking
`generate(rid, prompt, limit, *, emit, stopped)` and `flush()` methods
on a single worker thread. Give that
worker exclusive use of both controller pipes and the GPU executor.
Pass a thread-safe cancellation flag's `is_set` method as `stopped`.
Forward events to the event loop in order and discard late callbacks
for retired request IDs. The event loop must never send its own cancel
command to the decoder's scheduler.

Each event carries the frontend request ID. Only committed token IDs
reach `emit`. A length finish accompanies the last token. EOS produces a
separate terminal `stop` event without the stop ID. The [chat handler](../serving/chat.py)
buffers tool-enabled turns and validates the entire reply before releasing
any call. Token events alone never authorize a tool invocation.

Cancellation cannot interrupt a running kernel. The worker polls before
the next launch, after the synchronized proposal, after promotion and before
each event.
It cancels and drains a staged proposal or releases an idle scheduler
request between rounds. Cancellation during publication suppresses unsent
IDs from that committed round. The worker checks that scheduler pins and
reservations drained before emitting a terminal `cancelled` event. If a
worker call raises during generation, close both controllers and discard
the worker.

`stats()` returns a copy of the last completed round's snapshot, so
event-loop readers never touch the pipes. It includes scheduler pool
counters and the following lifetime totals. Flushing is limited to
idle periods and preserves these totals.

| Field | Count |
| --- | --- |
| `rounds` | Synchronized target forwards, including empty drafts |
| `proposed` | Draft IDs submitted, including later cancellations |
| `accepted` | Matching draft IDs in committed rounds |
| `cancelled_rounds` | Staged proposals rolled back on cancellation |
| `generated_tokens` | Committed non-EOS IDs, including any suppressed before delivery |

## Evidence boundary

The standalone verifier contracts cover transaction arithmetic, the
longest matching prefix and its ticket lifecycle. In the scheduler the
additional contracts cover the prefix witness, retained and rejected
extents, consumption of the destination grant, publication count and
output budget. [AnTT](../proofs/SpecBatch.antt) connects the first mismatch
to exclusion of every longer matching prefix. The Rust-dialect pipe still
binds the correct request, launch, predictions and grant, allocates pages
and applies the result to the token vector, cache and pin counts. Those
connections require runtime tests, as do EOS configuration, the Python
adapter, GPU execution, copies and scrubbing. A truthful matching
quiescence receipt is a precondition for reuse. A timeout or an interrupted
worker cannot supply it. An HTTP stop racing the last worker poll can still
suppress delivery of a committed batch. The scheduler's cancellation
guarantee starts when it observes cancellation. The [HTTP adapter](http.md)
drops queued output on Stop. It waits for the executor to finish before
confirming DELETE. The [cancellation regression](../tests/cancel_fence.py)
holds the worker after its last stop check and attempts a late publication.
After a worker, device or protocol
failure, discard the session. There is no crash recovery across the
two controllers. This path excludes sampling, tree drafts, recurrent
state rollback, distributed speculation and concurrent requests. BF16
rounding can change close argmax decisions across execution shapes.
The regression measures one workload and makes no throughput claim.

Two upstream tests motivate the boundary checks. TokenSpeed's
[tail reservation test](https://github.com/lightseekorg/tokenspeed/blob/618fe9d4fd13372fcd72357798655a75fcbf218d/tokenspeed-scheduler/tests/cpp/test_capacity_model.cpp#L367-L398)
checks the full physical write window near the output cap. This decoder
also shortens the launch there. SGLang's
[accepted-slot test](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/test/registered/unit/spec/test_move_accept_tokens_targets.py#L25-L86)
motivates keeping an immutable snapshot of the launch pages while the
scheduler assigns destination pages.
