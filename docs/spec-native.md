# Greedy n-gram speculative decoding

`--serve-spec` uses repeated token sequences in the request itself as
drafts. It verifies them with the target model on one GPU and can batch
up to eight rows. The host owns proposals, launch tickets, cleanup grants
and SSE publication. The [Rust executor](device.md) packs target positions,
runs the model and fences CUDA suffix clearing on one forward/cleanup
socket. The served layout is greedy Qwen3-0.6B. Split serving, HiCache,
TP, grammar constraints, draft models and DFlash are outside this mode.

## Run and check

Set `BINARY` to the [checked host](build.md#local-build) and build
[`DEVICE`](device.md#cpu-quick-start). Run from the project root.
The regression starts its own test workers. Start the second command
for the interactive request below.

```bash
.venv/bin/python -B -m tests.spec_reactor --binary "$BINARY"
"$DEVICE" --mode spec --model mock --port 9101
```

In another terminal run `"$BINARY" --serve-spec 9100 9101`. Both sockets bind
to loopback. The device port must be trusted and dedicated to one host.
For example, submit a repeated prompt through the private token API.

```bash
curl -N -H 'Content-Type: text/plain' --data '8 10 11 12 13 14 10 11 12 13 14 10' \
  http://127.0.0.1:9100/generate/1
```

The first number is the output limit. Use a fresh request ID for each
call. Use `DELETE /generate/1` for an in-flight stop, `GET /metrics` for
aggregate counters and `POST /drain` to finish outstanding work and exit.
After the first speculative grant, metrics include `spec_rounds` and
`spec_proposed` for granted proposals including cancelled requests,
`spec_accepted` for committed drafts and `spec_rescrubs` for late stops.

The [CPU test](../tests/spec_reactor.py) holds replies across cancellation,
injects stale and mixed receipts, inspects mock page contents and drives
loopback SSE. Its mock-worker runs compare complete causal checksums on
cold, warm and concurrent requests. The
[standalone verifier](../protocols/spec/) is a separate differential oracle.
For the GPU check, use a local BF16 Qwen3-0.6B checkpoint and the
[model test dependencies](device.md#qwen3-06b-on-linux).

```bash
.venv/bin/python -B -m tests.spec_reactor --binary "$BINARY" --model "$MODEL"
```

For the Rust model, the [native mode probe](device.md#python-free-qwen-worker)
checks acceptance and rejection against greedy compute, holds a verification
reply across Stop, and checks actual replay and scrub counters. See the
[single-GPU results](../notes/protocols.md#native-qwen-verification-and-tier-recovery).

The `spec_reactor` GPU trace uses the [Python reference adapter](../serving/spec_device.py)
and compares cold and warm sequences with Transformers. The adapter warms
prefill, decode and multi-position predictions before readiness. The test
holds a synchronized cleanup receipt on a mixed batch, sends Stop,
inspects the GPU tensors after both cleanup grants and repeats the
request. To compare the Rust executor and reference adapter, use
[device parity](device.md#reproduce-the-checks) with `--mode spec`.
These are correctness checks.

### Recorded one-L4 result

On one L4, `modesSpec6` matched all 12 greedy Qwen3-0.6B IDs from eager
Transformers on a repetitive prompt, cold, warm and after recovery. The
warm request reused 144 tokens. In the late Stop test the model accepted
all three proposals, so the first cleanup was empty. Stop replaced grant
17 with grant 18. The test checked that slots 144 through 161 were zero
in all 56 K/V tensors, the prefix remained identical and the peer finished.
Six requests drained with one cancellation and no outstanding pins or
commitments. A previous attempt (`modesSpec5`) hit the batch watchdog on
the first cold request. The successful run kept the 120-second batch
deadline and moved kernel warmup before readiness.

## State and wire protocol

1. Reuse full prefix pages and reserve worst-case capacity. Chunked
   prefill runs normally. On the final chunk or decode, use the longest
   repeated suffix of up to eight IDs within the last 512 endpoints.
   Propose up to four IDs, stopping before either Qwen EOS ID. Leave
   one output slot for a correction or bonus. Only the private pending
   suffix and draft may be written. Additional pages are pinned from the
   existing reservation before launch, so promotion requires no copy.
2. The worker evaluates all positions causally in one packed forward,
   synchronizes and returns target IDs following the pending suffix and
   every proposed token. Rows with zero proposed IDs use ordinary
   completion. For each other row, compare IDs, check the first-mismatch
   witness and compute the retained end. Grant a fresh cleanup ticket
   for the rejected tail, including an empty interval on full acceptance.
3. The worker zeros the granted interval and synchronizes before replying.
   Only the matching receipt authorizes publication. If a stop races
   cleanup, keep the pins and require a second fresh receipt covering the
   entire provisional suffix. A stop before the first grant selects that
   wider extent immediately. Scrubbing never touches the shared prefix.
   A stopped stream gets no further commits. Already queued frames can
   still be delivered.
4. Append only the accepted IDs and the correction or bonus, excluding
   EOS. Publish newly completed pages only through the retained KV end.
   Return unused tail pages to reservation credit on continuation or
   retire the row once at terminal settlement. Pack each committed
   window into a single bounded output queue slot with individual SSE
   events. The next packed launch waits for every issued row to settle.

The little-endian SPC1 handshake uses the ordinary layout header with
magic `0x53504331`, 256 pages of width 16 and batch limit 8. The worker
responds with `SPC1`. A nonzero 32-bit count precedes that many 32-bit
draft widths and ordinary packed rows including draft IDs. Zero marks a
cleanup command followed by `<QQQII` for request, launch, grant, clear
start and end. All replies use `<QQQ6I`. Grant zero carries prediction
count and up to five valid IDs. A positive grant carries a quiescence
bit, clear start and end. Unused words must be zero. Every new grant
supersedes the previous one. There is at most one wider cleanup per row.

## Proof and trust boundary

[Phase selection](../src/spec_gate.rt) specifies live identity, grant
and extent matching and the late-stop branch. The reactor calls the
[same acceptance, window and settlement functions](../src/spec_batch.rt)
as the serial pipe. [Suffix retraction](../src/ledger.rt) checks the
reported cleanup interval, unique page table and single-reader suffix
before restoring future demand for a continuing request. The worker must
have finished the cleanup, and the caller must identify private pages.
The [Rust-dialect caller](../src/spec_native.rt)
connects the real request, target vector, current page table, proof
arguments, receipt and output frames. That composition is tested and
remains outside the functional proof.

The [worker](../native/device/src/wire.rs) is trusted to execute the given
rows against the right physical pages, report correct causal predictions,
clear exactly the specified intervals and quiesce every user before a
reply. The fixed-width forward reply itself attests to synchronized
completion. The worker, transport, PyTorch and GPU kernels are trusted.
Progress assumes fair service and timely, correct device responses.
A stalled or broken link fails the instance closed. Start a fresh host
and pool after failure. A timeout never grants permission to reuse KV.
