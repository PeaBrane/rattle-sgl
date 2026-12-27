# Asynchronous GPU and CPU KV pages

## Integrated host

The [native host](../src/main.rt) uses the same HTTP registry, admission,
radix pool and cancellation path as the aggregate server. A [native GPU
worker](device.md) exposes three private loopback ports
for compute, spill and restore, in that order. Start it on an isolated
Linux machine and pass its ports to a matching checked binary. Use
`--model mock` for checksum storage. The public chat runs separately.

```sh
"$DEVICE" --mode tier --model "$MODEL"
"$BINARY" --serve-hicache 9010 "$COMPUTE" "$SPILL" "$RESTORE"
```

Build `DEVICE` with the [GPU feature](device.md) for real inference.
The [Rust copy adapter](../native/cuda/src/tier.rs) owns the pinned host
pool and two independent CUDA streams. A lane replies only after the
event for all planes in its batch. An interrupted enqueue must drain its
stream or fail the process. The three lanes share a startup identity,
as in [split serving](disagg.md).
Each lane can hold one batch of up to eight rows. A request can own one
issued operation at a time. Compute stops at the next 16-token page
boundary. A newly computed full page waits for its spill acknowledgement
before either the prediction or page becomes visible, unless an exact
CPU image already exists. An unrelated request can compute during a copy.
Restore requires one more prompt token beyond the full page so the last
logit can be recomputed. The 512 host slots give no admission credit
against the 256 device pages. Eviction selects an idle slot by ticket age.

Each CPU slot stores the complete token prefix within one immutable
model, layout and worker lifetime. Matching only the last page would let
two forks reuse incompatible KV. A retained child can be restored after
its parent was recomputed. Reuse assumes the same model semantics across
batch shapes. BF16 rounding may change the result near a logit tie.
The optional `--kv-events` view includes GPU-resident prefixes only.
Keep it private because it contains raw token IDs. An idle
`POST /drop_gpu` clears GPU metadata while preserving CPU images and
hit counters. Active or waiting requests return 409. The metrics endpoint
adds `cpu_cached`, `dma`, `spills` and `restores`.

The [checked lane decisions](../src/tier_gate.rt) reject stale or crossed
replies and suppress publication on cancellation. The [page transitions](../src/page.rt)
bind both copy endpoints to a ticket and allocation generations.
The [Rust-dialect coordinator](../src/tier.rt) constructs the views,
maintains the directory and applies those decisions. It remains trusted.
An issued copy retains its pins through cancellation until a matching,
quiescent reply arrives. On ambiguous failure, discard the entire
incarnation. Progress depends on fair dispatch, delivery and terminating
device work. No timeout authorizes page reuse.

```sh
modal run tools/validate.py --mode cpu --binary "$BINARY" --out results/cpu
modal run tools/validate.py --mode tier-native --binary "$BINARY" --out results/tier
```

### One-L4 validation with the Python reference worker

In `comboTier2`, the [Qwen3-0.6B test](../tests/tier_qwen.py) compared
13 requests against the same model implementation with private KV,
replaying observed compute shapes and input tokens. All emitted IDs
matched. The cold and restored prompts gave the same 12 tokens. The
server published 75 spills and 41 restores, leaving 75 CPU pages cached
and zero outstanding transfers, pins or reservations.

The test withheld one spill and one restore reply after synchronization.
Both requests stopped without delivering a token. Two page pins remained
while an unrelated request produced eight tokens. Releasing the replies
one at a time retired the pins without publishing either cancelled copy.
Before serving, a separate probe verified all 56 K/V planes and injected a
partial restore failure after one plane. The stream drained before return.

CUDA event intervals for compute overlapped 40 spill and 12 restore
intervals. These intervals include possible launch gaps. Establishing
hardware utilization or a throughput improvement requires a separate test.

`modesTier6` repeated the test with the [combined reservation
ledger](../notes/scheduler.md#validation-record). All 13 requests matched
replay, including the two Stops. The peer finished while two pins and two
copy tickets were held. The host again recorded 75 spills, 41 restores
and zero outstanding transfers, pins or commitments at drain.

See the [standalone protocol](../protocols/hicache/) for isolated transition
checks and the [archived Python worker](https://github.com/PeaBrane/rattle-sgl/blob/d48929c69fb98c3bea5c328ccdfd61cf4f8d0abf/docs/hicache.md)
for the earlier single-request experiment.
