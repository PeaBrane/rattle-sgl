# Asynchronous GPU and CPU KV pages

HiCache keeps full KV pages in pinned host memory for later GPU restores.
Compute, spill and restore use independent lanes. Choose standalone
`--serve-hicache`, [`--serve-peer`](#peer-kv-pulls) to fetch CPU images
from other replicas, or [`--serve-split-peer`](disagg.md#cross-process-peer-hicache)
for separate prefill and decode CPU caches. An outstanding copy holds
its pages until the matching completion fence, even after Stop.

## Integrated host

Start the [Rust executor](device.md), then pass its three advertised
loopback ports to the [checked host](build.md#local-build) in compute,
spill and restore order. Set `MODEL=mock` for checksum storage, or use
a local Qwen3-0.6B checkpoint and a GPU build of `DEVICE`.

```sh
"$DEVICE" --mode tier --model "$MODEL"
"$BINARY" --serve-hicache 9010 "$COMPUTE" "$SPILL" "$RESTORE"
```

The [Rust copy adapter](../native/cuda/src/tier.rs) owns the pinned host
pool and two independent copy streams on one GPU. A lane acknowledges
its batch only after the completion event for all KV planes. An
interrupted enqueue must drain its stream or fail the process. The
three lanes share a startup identity.
Each lane can hold one batch of up to eight rows. A request can own one
issued operation at a time. Compute stops at the next 16-token page
boundary. A newly computed full page waits for its spill acknowledgement
before either the prediction or page becomes visible, unless an exact
CPU image already exists. An unrelated request can compute during a copy.
To restore a full page, the prompt must include at least one more token
to recompute its final prediction. Admission funds the request from the
256 device pages. The CPU cache holds up to 512 images and evicts idle
images by ticket age.

Each CPU slot holds the KV for one page. Its identity includes every
preceding token in the prefix within one model, layout and worker
lifetime. A retained child can be restored after its parent is
recomputed. Reuse assumes compatible model semantics across batch
shapes. BF16 rounding may change the result near a logit tie.
The optional `--kv-events` view includes GPU-resident prefixes only.
Keep it private because it contains raw token IDs. An idle
`POST /drop_gpu` clears GPU metadata while preserving CPU images and
hit counters. It returns 409 while requests or split writebacks are
outstanding. The metrics endpoint adds
`cpu_cached`, `dma`, `spills` and `restores`.

The [shared scheduler decision](../src/schedule.rt) selects among compute,
spill, restore and eligible peer pulls. The [checked lane decisions](../src/tier_gate.rt)
reject stale or crossed replies and suppress publication on cancellation.
The [page transitions](../src/page.rt) bind both copy endpoints to a
ticket and allocation generations.
The [Rust-dialect coordinator](../src/tier.rt) constructs the views,
maintains the directory and applies those decisions. It remains trusted.
An issued copy retains its pins through cancellation until a matching,
quiescent reply arrives. On ambiguous failure, discard the entire
incarnation. Progress depends on fair dispatch, delivery and terminating
device work. No timeout authorizes page reuse.

Run the [controlled tier test](../tests/tier_reactor.py) on CPU to hold
copy receipts across Stop. The [CPU trace](../tests/tier_qwen.py)
also checks cancellation, prefix provenance and recovery against
full-history checksums. The optional Modal command runs the
[native mode probe](device.md#python-free-qwen-worker) on one L4 with
the default Linux release executor.

```sh
.venv/bin/python -B -m tests.tier_reactor --binary "$BINARY"
SGL_EXECUTOR="$DEVICE" .venv/bin/python -B -m tests.tier_qwen --binary "$BINARY" --model mock --out results/mock-tier.json
modal run tools/validate.py --mode tier-native --binary "$BINARY" \
    --executor "$DEVICE" --out results/tier
```

## Peer KV pulls

Peer mode runs independent aggregate replicas with HiCache. Each replica
runs the full request and can pull a retained CPU image from another
replica. A [split replica](disagg.md#cross-process-peer-hicache) participates
through its prefill process and can export full pages from either CPU arena,
including pages generated solely by decode. The frontend routes to one
token host per replica. Peer TCP sends raw tokens and KV in plaintext.
Use network isolation and static trusted workers for access control.
Configure the same nonzero
`--peer-domain` only for replicas with identical weights and tokenizer
and compatible page layout and KV semantics. Set `--route-epoch` on each
host and increase it when replacing that host at the same port.

For two loopback checksum replicas, run the commands in separate terminals.
Substitute the five ports each executor prints, in compute, spill, restore,
pull and export order. Each `--peer` maps the donor's token host port to its
separate data listener. `MODEL` supplies the frontend's tokenizer files.

```sh
"$DEVICE" --mode peer --model mock --peer-listen 127.0.0.1:9211 --peer 9012=127.0.0.1:9212
"$DEVICE" --mode peer --model mock --peer-listen 127.0.0.1:9212 --peer 9011=127.0.0.1:9211
"$BINARY" --serve-peer 9011 "$COMPUTE_A" "$SPILL_A" "$RESTORE_A" "$PULL_A" "$EXPORT_A" \
    --route-epoch 1 --peer-domain 7
"$BINARY" --serve-peer 9012 "$COMPUTE_B" "$SPILL_B" "$RESTORE_B" "$PULL_B" "$EXPORT_B" \
    --route-epoch 1 --peer-domain 7
"$FRONTEND" 9011,9012 9021 Qwen3-0.6B "$MODEL" "$ROUTE" 11 --peer
```

The [CRTC hint](local-index.md#peer-routing) suggests an import range.
An exact local image wins. The donor pins a CPU image by the complete
token prefix, stages a private copy, then releases its read pin after
the matching local receipt. The destination reserves an unpublished
CPU slot and waits for a complete response before writing it. Only a
matching, successful receipt for a live request can publish the image.
The normal restore lane then moves it to GPU. One import and one export
can be pending per replica. A refused or unavailable peer image falls
back to local service. An ambiguous local failure is fail-stop. Recovery
requires restarting the affected host and executor with fresh pools.

[Rattle's peer transitions](../src/peer_gate.rt) cover full-prefix
matching, pin and reservation changes, ticket and generation checks,
and settlement. The [Rattle host coordinator](../src/peer.rt),
[Rust peer transport](../native/device/src/peer.rs), adapter layout and
truthful completion are trusted integration boundaries.
The host reports `peer_imports`, `peer_exports`, `peer_misses` and
`peer_pending`. The [checksum test](../tests/peer_cache.py) exercises
route hints, exact-lineage misses, stale epochs, cancellation, donor
loss and drain. It takes the host, executor and route binaries in that
order. Add `--frontend "$FRONTEND"` to exercise a real HTTP disconnect
and retry via a Rust frontend and two CPU workers.

### One-L4 peer validation

Before removal of the PyTorch model adapter, the
[reuse driver](../tests/reuse_parity.py) ran two Qwen3-0.6B BF16
workers on one L4, with checkpoint `c1899de`, checked host `cbffdf2d021d`
and Rust executor `20513521787d`. The 157-token prompt left nine complete
16-token pages eligible for reuse. Stop arrived while a successful
import receipt was held. The cancelled request published no page or token.
The next request imported and restored all nine pages. Repeating it
hit 144 tokens on the GPU with no peer traffic. A stale epoch produced
one miss and local computation.

Each of four eight-token comparisons matched the corresponding reference
IDs. All workers drained. This checks KV contents indirectly through
generation. The test supplied the hint directly and used loopback TCP.
The [routing tests](local-index.md) cover hint selection separately.
Hardware evidence is in `control/peer12/peerL4a/peer.json`.

### One-L4 validation with the Python reference worker

These recorded runs used a single replica with local spill and restore.

In `comboTier2`, the former Qwen3-0.6B test compared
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
