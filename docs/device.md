# Native device worker

The [Rattle host](reactor.md) grants work and controls each request. A single
`sgl-executor` process accepts one host on loopback. It owns the binary
protocol, physical batch layouts, stream completion and KV movement. Only
logical pages, token IDs, request IDs and tickets cross the sockets. Use an
isolated machine. These links have no authentication.

## CPU quick start

Build from the repository root with Rust 1.90 or later. Set `BINARY` to the
[checked host](build.md). The default executor has a causal checksum model
and no Python, CUDA or NIXL dependency.

```sh
cargo build --release --locked --manifest-path native/executor/Cargo.toml
DEVICE=native/executor/target/release/sgl-executor
.venv/bin/python -B -m tests.native_device "$BINARY" "$DEVICE"
"$DEVICE" --mode compute --model mock --port 9011
```

The last command waits for a host. In another terminal start
`"$BINARY" --serve 9010 9011`. For other modes copy **all** printed
`DEVICE` ports in order after the HTTP port. Use a new pair of processes
after drain or failure. The first column is the executor's `--mode`.

| Mode | Host flag | Port order | Real model |
| --- | --- | --- | --- |
| compute | `--serve` | forward | One GPU |
| [tier](hicache.md) | `--serve-hicache` | forward, spill, restore | One GPU and pinned host memory |
| [spec](spec-native.md) | `--serve-spec` | forward and scrub | One GPU |
| [pd](disagg.md) | `--serve-pd` | prefill, decode, forward copy, reverse copy | Two GPUs in one process with NIXL |

## Qwen3-0.6B on Linux

Use a local BF16 checkpoint and the same Python environment for building
and running. The [model](../serving/qwen.py) needs PyTorch, FlashInfer and
safetensors. Tests also need Transformers. An embedded interpreter must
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
loader path at runtime. For PD, replace `--features gpu` with
`--features nixl` and use the [NIXL setup](../native/transfer/README.md).
A missing library or missing VRAM support fails startup. The Python
reference workers remain available for migration tests.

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
5. A success reply permits settlement of that exact ticket. Stop
   suppresses future output commits while device work still holds its
   pages. Previously queued bytes can arrive after Stop.

The model must preserve addresses, plane order, device and dtype, keep its
own temporaries alive on exceptions and join every auxiliary producer to
the reported stream. The process intentionally retains each model until
exit, including on uncertain transfers. A timeout, worker death or failed
link cannot establish that an external resource is safe to reuse. Discard
the incarnation and never attach a replacement worker to the old pool.
The [row proofs](build.md) rely on the adapter and driver for truthful
completion. They do not verify PyTorch, CUDA, UCX, NIXL or their bindings.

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
delivered ID to the recovery. Repeat with each supported mode, then five
rounds and a fresh report. Only compute times balanced serial warm-prefix
requests. The [split replay](disagg.md#two-l4-validation-with-the-rust-nixl-worker)
compares workers on the same recorded batches.
All arms share the same numerical implementation. This checks the device
migration, independently of the [SGLang comparison](benchmark.md).
See the [worker measurements](../notes/measurements.md#native-device-worker).
