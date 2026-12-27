# Greedy speculative decoding on Qwen3-0.6B

[The decoder](../serving/speculative.py) serves one sequence at a time on
one GPU. It reuses the [Qwen executor](../serving/qwen.py), the existing
[page scheduler](../src/main.rt) and a separate
[Rattle transaction controller](../protocols/spec/src/transaction.rt).
The [HTTP backend](../serving/spec_backend.py) is opt-in. The public demo
is unchanged.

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
output limits of one and three. A real greedy ID is designated as a stop
token to force both proposed and unexpected stops. This test does not
depend on the model spontaneously terminating. The final JSON reports
per-round acceptance for automatic proposals separately from forced cases.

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
3. After GPU synchronization, the verifier consumes the live ticket.
   A match of length A keeps the old KV base plus the pending span plus
   A. The correction or bonus is pending input for the next round unless
   generation ends. A target stop is filtered by the scheduler.
4. The host zeros rejected slots before publication. The scheduler's
   private partial page can hold the start of the draft. Another
   ceil(width / page size) scratch pages cover any overflow. As the
   scheduler assigns new pages, the host moves the accepted portion out
   of scratch and synchronizes before acknowledging those writes.
   Accepted tokens pass through ordinary scheduler completions without
   rerunning Qwen.
5. A stale reply leaves the live trial untouched. A cancellation between
   staging and commitment clears the entire provisional span, synchronizes
   and retires the cancelled scheduler row. No output is released.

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
the next launch, after the synchronized proposal and before each event.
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

Rattle contracts cover the transaction arithmetic, prefix decision and
ticket lifecycle. The Python adapter, subprocess orchestration, page
copies, GPU computations and fences need runtime tests. After a worker, device or protocol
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
