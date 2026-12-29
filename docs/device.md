# Native device worker

The [Rattle token host](reactor.md) schedules requests and grants access to
logical KV pages. `sgl-executor` is its Rust device process. It packs batches,
runs the model, moves KV and acknowledges completion only after the
required device fence. The real-model path embeds a
[PyTorch Qwen3-0.6B plugin](../serving/qwen.py).

Choose a worker topology below. Each executor session pairs with one
host over trusted loopback. Peer modes also expose a separate private TCP
listener for raw KV.

## CPU quick start

From the repository root, build with Rust 1.90 or later and set `BINARY` to
the [checked host](build.md#local-build). The checksum worker needs no
Python, CUDA or NIXL. The optional regression uses the project's Python
environment to start the host and worker itself.

```sh
cargo build --release --locked --manifest-path native/executor/Cargo.toml
DEVICE=native/executor/target/release/sgl-executor
.venv/bin/python -B -m tests.native_device "$BINARY" "$DEVICE"
```

Run `"$DEVICE" --mode compute --model mock --port 9011` in one terminal,
then `"$BINARY" --serve 9010 9011` in another. Send a request with the
[token API quick start](reactor.md#run-on-linux). For other modes,
pass the host-facing ports from the `DEVICE` banner after the token
HTTP port, in the order below. Restart the pair or group with fresh pools
after drain or failure.

| Mode | Host flag | Port order | Real model |
| --- | --- | --- | --- |
| compute | `--serve` | forward | One GPU |
| [tier](hicache.md) | `--serve-hicache` | forward, spill, restore | One GPU and pinned host memory |
| [spec](spec-native.md) | `--serve-spec` | One shared forward and scrub port | One GPU |
| [pd](disagg.md) | `--serve-pd` (lazy), `--serve-pd-eager` (eager) | prefill, decode, forward copy, reverse copy | Two GPUs in one process with NIXL |
| [peer](hicache.md#peer-kv-pulls) | `--serve-peer` with `--route-epoch` and `--peer-domain` | forward, spill, restore, pull, export | One GPU and pinned host memory per replica |
| [prefill + decode](disagg.md#cross-process-peer-hicache) | `--serve-split-peer` with `--route-epoch` and `--peer-domain` | Seven prefill ports, then decode forward, spill and restore | Two GPUs in separate processes on one host, each with HiCache |

Both `peer` and `prefill` require `--peer-listen IP:PORT`. Configure any
donors with `--peer HOSTPORT=IP:PORT`. The split worker's private transfer
port goes to `prefill --decode-port`, outside the host port list.
[TP2](tp_native.md) uses a separate rank fixture.

## Qwen3-0.6B on Linux

Set `MODEL` to a local BF16 Qwen3-0.6B checkpoint. Build and run with the
same Python environment containing PyTorch, FlashInfer and safetensors.
Model parity tests also need Transformers. The embedded interpreter must
find both the project and its packages. Use only trusted import directories.

```sh
export PYO3_PYTHON="$PWD/.venv/bin/python"
export PYTHONPATH="$PWD:$("$PYO3_PYTHON" -c 'import site,os;print(os.pathsep.join(site.getsitepackages()))')"
cargo build --locked --release --features gpu --manifest-path native/executor/Cargo.toml
DEVICE=native/executor/target/release/sgl-executor
"$DEVICE" --model "$MODEL" --mode compute --port 9011
```

The build needs a shared libpython matching that interpreter. If its
reported library path points to a build machine, pass the real directory
with `RUSTFLAGS="-L native=/path/to/lib"` and include it on the dynamic
loader path at runtime. For single-process PD, build with `--features nixl`
and follow the [NIXL setup](../native/transfer/README.md). The two-process
split worker uses the GPU feature and [host-staged TCP](disagg.md#cross-process-peer-hicache).
Start the host after the executor prints its port. The host listens for
generation once the device reports ready.

## Who owns a batch

1. The [protocol worker](../native/device/src/wire.rs) bounds the frame,
   checks the page table and rejects conflicting writes within a batch.
   Cross-lane exclusion and truthful request identity come from the host.
2. The [packer](../native/executor/src/pack.rs) emits contiguous int32
   token, position and physical slot arrays, FlashInfer page tables and
   logit indices. Reserved suffix pages stay outside the attention plan.
3. The model owns weights, fixed KV tensors, graph capture and launch.
   It submits a copy of greedy IDs to pinned memory on its explicit
   stream. The [Rust adapter](../native/executor/src/gpu.rs) retains
   input, output or exception through the stream event. It waits outside
   the GIL and reads predictions only after the event succeeds.
4. [CUDA](../native/cuda/src/lib.rs) also fences each spill, restore or
   granted speculative scrub. The host controls residency, eviction and
   the size of any rollback. [NIXL](../native/transfer/) registers both
   pools, copies authorized slot intervals and waits for a terminal
   success. Both PD directions share one serialized transfer agent.
   The [Rust peer adapter](../native/device/src/peer.rs) stages CPU
   images over TCP. Each Rattle host grants and settles logical slots
   in its own pools. The adapter supplies the bytes and receipt.
5. A success reply permits the host to settle that exact ticket.

The model must preserve addresses, plane order, device and dtype, keep its
temporaries alive on exceptions and join every auxiliary producer to the
reported stream. The process retains each model until exit, including on
uncertain transfers. A timeout or lost connection cannot establish quiescence.
Never attach a replacement worker to the old pool.
The [row proofs](build.md#ordinary-row-lifecycle) rely
on the adapter and driver for truthful completion and physical quiescence.
PyTorch, CUDA, UCX, NIXL and their bindings remain outside the proofs.

## Reproduce the checks

```sh
for crate in device cuda transfer executor; do
    cargo test --locked --release --manifest-path "native/$crate/Cargo.toml" || exit 1
done
"$PYO3_PYTHON" -B -m tests.device_failure --worker "$DEVICE"
# Two GPUs and the nixl feature only
"$PYO3_PYTHON" -B -m tests.device_transfer --worker "$DEVICE"
"$PYO3_PYTHON" -B -m tests.device_parity --binary "$BINARY" --worker "$DEVICE" \
    --model "$MODEL" --mode compute --rounds 1 --report results/compute-smoke.json
```

The failure test substitutes a tiny plugin, injects a Python exception
while CUDA work is pending and checks that the worker fences the stream,
withholds the reply and exits unsuccessfully. The transfer test copies
noncontiguous slots in two planes and checks every slot on each destination,
including untouched values. Neither test loads model weights.

The parity test runs the reference worker twice before comparing native
token IDs, cancellation, recovery and drain. With a mock it holds a real
worker reply across Stop and checks that the host keeps the pages pinned.
On a GPU it sends Stop after reading the first token and compares every
delivered ID to the recovery. The `pd` parity arm uses eager mode. The
[reuse tests](../notes/protocols.md#peer-and-split-reuse-checks) compare
lazy split with eager and cold controls and check peer transfers.
Repeat with each supported parity mode, then five rounds and a fresh
report. Only compute times balanced serial warm-prefix requests.
The [split replay](disagg.md#two-l4-validation-with-the-rust-nixl-worker)
compares workers on the same recorded batches.
All arms share the same numerical implementation. This checks the device
migration, independently of the [SGLang comparison](benchmark.md).
See the [worker measurements](../notes/measurements.md#native-device-worker).
