# Native device worker

The [Rattle token host](reactor.md) schedules requests and grants access to
logical KV pages. `sgl-executor` is its Rust device process. It packs batches,
runs the model, moves KV and acknowledges completion only after the
required device fence. The [Python-free worker](#python-free-qwen-worker)
implements all the modes below for BF16 Qwen3-0.6B. The
[PyTorch plugin](../serving/qwen.py) is an optional comparison backend.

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
| pipeline | `--serve-pipeline` | forward with two outstanding batches | One GPU |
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

Set `MODEL` to a local BF16 Qwen3-0.6B checkpoint.

### Optional PyTorch worker

Build and run with the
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
loader path at runtime. For single-process PD with PyTorch, build with `--features gpu,nixl`
and follow the [NIXL setup](../native/transfer/README.md). The two-process
split worker uses the GPU feature and [host-staged TCP](disagg.md#cross-process-peer-hicache).
Start the host after the executor prints its port. The host listens for
generation once the device reports ready.

### Python-free Qwen worker

Use a single unsharded BF16 Qwen3-0.6B checkpoint with tied embeddings.
The [loader](../native/executor/src/forward/weights.rs) checks the configuration,
tensor shapes and dtypes before allocating model tensors. The build needs
Rust. Execution needs an SM80 or newer CUDA device, the NVIDIA driver and
matching cuBLAS and NVRTC shared libraries (CUDA 12 or 13) on the loader path.

```sh
cargo build --locked --release --features native-gpu --manifest-path native/executor/Cargo.toml \
    --target-dir native/executor/target/native
NATIVE=native/executor/target/native/release/sgl-executor
"$NATIVE" --backend native --model "$MODEL" --mode pipeline --port 9011
# In a second terminal
"$BINARY" --serve-pipeline 9010 9011
```

Use `--mode compute` with `--serve` for one batch at a time. The explicit
`--backend native` selects the Rust backend and fails if it is unavailable.
The Rust [model](../native/executor/src/forward/model.rs) runs all 28 layers,
using cuBLAS for projections and [NVRTC kernels](../native/executor/src/forward/kernels.cu)
for operations including RoPE, paged attention and greedy selection.
Decode graph warmup compares replay against eager execution. Native-only
builds select Rust automatically. When the optional `gpu` feature is also
enabled, pass `--backend native` explicitly to select Rust.

Use `--features native-gpu` for spec, tier, peer and the two split roles.
Use `--features nixl` for in-process PD with two GPUs. This adds NIXL
without PyO3. Both registered pools remain live until process exit, even
on registration failure. Restart the worker after any failed session.

Speculation warms up to eight ordinary decode graphs and eleven verification
graphs. A single row can have one to four drafts. Larger captured batches
use four drafts per row. Each captured row has one pending input before
the drafts. This selects every input and keeps captured pointers stable as
page counts change. Other verification shapes use eager Rust execution.
The host checks the selected suffix and reply length per launch. The
worker derives replay eligibility again from SPC1. CUDA and the wire
implementation remain trusted.

Run the CPU driver mock with `.venv/bin/python -B tests/native_abi/check.py`.
It checks launch arguments, replay and cleanup without computing logits.
For a single GPU, the following probe compares speculative and tiered
output to native greedy execution and checks cancellation and receipts.
It needs `tokenizer.json` alongside the model. Substitute `--model mock`
to exercise the same host protocol on CPU.

```sh
.venv/bin/python -B -m tests.native_modes --binary "$BINARY" --worker "$NATIVE" \
    --model "$MODEL" --out native-modes.json
```

## Two batches in flight

Pair executor `--mode pipeline` with host `--serve-pipeline`. The token HTTP
API stays the same. The private compute link changes from SGL2 to SGL3.
All integer fields use little-endian encoding. The worker rejects the wrong
magic or an inconsistent descriptor before issuing work.

| Direction | SGL3 fields in order |
| --- | --- |
| Host → worker at startup | Four u32 values for magic `0x53474c33`, pool pages, page width and row limit |
| Worker → host after warmup | Four bytes `RDY2`, as in SGL2 |
| Host → worker for each batch | u32 row count, u32 graph bucket, then that many rows |
| Each row | u64 request ID, u64 ticket, u32 start, u32 page count, u32 input count, then u32 arrays of page IDs, token IDs and one physical slot per input |
| Worker → host after the fence | One 24-byte reply per row in order, with u64 request ID, u64 ticket, u32 token and u32 EOS flag |

The graph bucket is zero for a batch containing any multi-token row. For
an all-single-token batch it equals the row count. A physical slot for
logical position `p` is `pages[p / width] * width + p % width`, using
integer division. The slot array covers exactly the inputs starting at
`start`. A longer page table can include reserved pages beyond that span.

The [wire decoder](../native/device/src/wire.rs) is the only constructor
of `Dispatch`. The adapter gets a read-only view of a single layout, row
list, slot vector and graph bucket. A backend must opt into submission
and return an owned `Pending`. Unsupported backends reject the request.
The mock alone can return an already computed checksum.

The model ABI is private to the executor. The [packer](../native/executor/src/pack.rs)
fills one buffer with six consecutive int32 sections. They contain the
token, position and slot columns together, query offsets, page offsets,
page IDs, final page lengths and output indices. Lengths are in words.
Both backends consume that layout. The device link carries page and slot
numbers, never process-local CUDA addresses. On the PyTorch path, pipeline
startup requires `prepare_pipeline(max_rows)` to return `qwen-pipeline-v1`
before warmup. Its `launch` call takes the packed buffer, sizes, bank index
and graph bucket. Ordinary compute still uses the two-argument call.

* The host [checks page access](../src/access.rt) before sending work.
  Shared prefix readers can coexist. A compute write needs an unpublished
  page with one pin and no other access. The host reconstructs the map from
  live rows, including cancelled tickets, and tier transfers. This guard
  also runs on ordinary device submissions. Rank commands and peer link
  setup have separate checks.
* [Packing](../src/packing.rt) checks each write position in the issued
  suffix and computes its physical slot. The [graph gate](../src/graph_gate.rt)
  allows a prewarmed exact-size bucket only for one input per row, up to
  eight rows. The host checks for a free flight before admitting waiting
  requests so newly published prefixes can be reused.
* One thread submits work, another waits for CUDA events and returns replies
  in order. Both batches use **one ordered stream**. The native backend
  uses two pinned staging slots. PyTorch uses two attention planning banks.
  A waiting client can cancel while the GPU works. The host suppresses
  publication and retains the ticket until its own completion. A newer
  batch cannot extend the older batch's deadline.

The executable contracts establish individual access, slot and grant
decisions. Host enumeration, accurate pin counts and publication state,
positive row lengths, ticket ranges, frame serialization and the mapping
from logical pages to physical tensors remain caller obligations. CUDA,
cuBLAS, foreign allocations and truthful completion events are trusted.
Two pending replies show overlapping host lifetimes. They do not establish
parallel GPU execution or a throughput gain.

## Who owns a batch

1. The [protocol worker](../native/device/src/wire.rs) bounds the frame,
   checks the page table and rejects conflicting writes within a batch.
   Cross-lane exclusion and truthful request identity come from the host.
2. The [packer](../native/executor/src/pack.rs) emits contiguous int32
   token, position and physical slot arrays, FlashInfer page tables and
   logit indices. Reserved suffix pages stay outside the attention plan.
3. The model owns weights, fixed KV tensors, graph capture and launch.
   It submits a copy of greedy IDs to pinned memory on its explicit
   stream. The [PyTorch adapter](../native/executor/src/gpu.rs) retains
   input, output or exception through the stream event and waits outside
   the GIL. The [native driver](../native/executor/src/forward/driver.rs)
   keeps a lease on pinned staging through its event. Both read predictions
   only after completion.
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

Exercise SGL3 cancellation, a blocked third batch, late receipts, slot
validation and a queued fork on CPU with the checked host and mock worker.
The same suite runs 46 seeded requests per mode through SGL2 and SGL3.
Forks span page and chunk boundaries, including a page completed in decode.
Each wave checks streamed IDs, tokens, prefix hits and resource retirement.

```sh
.venv/bin/python -B -m tests.pipeline --binary "$BINARY" --executor "$DEVICE"
```

For the GPU comparison, the build commands above keep two release
executables at distinct paths. Set `DEVICE` to the `gpu` build,
`NATIVE` to the `native-gpu` build and use the same
`PYO3_PYTHON` and `PYTHONPATH` as above. The test runs the whole checkpoint
on a CUDA device and expects an existing local snapshot.

```sh
"$PYO3_PYTHON" -B -m tests.runtime_gpu --binary "$BINARY" --model "$MODEL" \
    --chat --native "$NATIVE" --out chat.json
"$PYO3_PYTHON" -B -m tests.runtime_gpu --binary "$BINARY" --model "$MODEL" \
    --executor "$DEVICE" --native "$NATIVE" --out stress.json
```

The chat probe sends eight templated prompts through the token HTTP API,
including translations, code and a pair of shared-prefix reading questions.
It runs one sequential and two concurrent rounds per native mode. It checks
up to 16 greedy tokens, EOS handling, cache hits and drain against uncached
BF16 Transformers with both eager attention and scaled dot product
attention (SDPA). The Python dependencies here are for the test and its
references. The native executable runs in a separate process.

The stress probe compares 12 greedy tokens per completed request to uncached
Transformers inference, including cold and warm prefill, a fork, concurrent
requests and recovery after Stop. It checks that every submission has a
fence and that both pipelines reached two outstanding replies. The native
worker also reports logical operations, captures and replays. These
counters are software receipts, separate from a CUDA profiler trace.

### Manual L4 probe

[Manual L4 parity](../.github/workflows/gpu.yml) only runs on a confirmed
owner dispatch from `main`. It has no Modal credentials, provisioning step
or scheduled trigger. It requires an isolated, disposable Linux x64 runner
labelled `rattle-sgl-l4` with one L4. Keep untrusted jobs off that runner.
Without a runner, use the same script directly on a trusted GPU machine.

Prepare the [pinned Rattle build environment](build.md#prepare-the-toolchain)
and the [Qwen environment](#qwen3-06b-on-linux). Export absolute paths
`RATTLE`, `PYO3_PYTHON` and `MODEL` outside the checkout. Make the CUDA
libraries available on the loader path. From the repository root run
`tools/ci_gpu.sh /path/to/new-output`. It checks the host verdict, builds
both workers, and uses the local snapshot offline. The native mode probe
checks speculative acceptance, rejection and Stop separately. It compares
restored KV and subsequent cache hits to a cold tier run, and checks the
same tokens against the compute worker. The chat probe with
`--executor` runs 24 requests plus one Stop per worker and mode, checking
recovery, graph replay on native, submission and fence counts, and exact
token parity against both references. The script keeps the JSON reports
locally. Actions prints the results and removes the temporary directory.
Add `--stress` to include the separate strict probe with known drift below.

### L4 results and limits

On Qwen3-0.6B revision `c1899de2` with BF16 weights, native chat matched
both references for all 48 requests (eight prompts, six runs each).
The outputs were 8–16 tokens long. This covers short greedy continuations
and does not measure chat quality or general model parity.

The strict [stress probe](../tests/runtime_gpu.py) **failed exact parity**.
All three paths matched
uncached Transformers eager attention on 15 of 16 completed requests.
The 16 requests reuse four prompts. Each path also cancelled a separate
request, recovered and drained with zero pinned pages or outstanding
commitments. Both pipelines peaked at two pending batches and recorded
176 submissions and 176 fences. The Rust backend captured eight graphs
and replayed them 156 times.

The mismatch was a 561-token repeating prompt paired with a cached
145-token request. On the same prefix through four generated tokens,
both workers chose token `6303` at step five. Uncached Transformers chose
`315` with BF16 eager attention and `6303` with either BF16 SDPA or
FP32 eager attention. The two PyTorch paths agreed throughout. The native
continuation differed from PyTorch starting at step six. Serial native
replay with 128-token prefill chunks reproduced the pipelined result on
two different page layouts. Changing the chunk size to 64 or 256 changed
the continuation. This shows numerical sensitivity and leaves exact
parity open. The test records the token IDs before failing.

### Existing device and transfer checks

```sh
for crate in device cuda transfer executor; do
    cargo test --locked --release --manifest-path "native/$crate/Cargo.toml" || exit 1
done
"$PYO3_PYTHON" -B -m tests.device_failure --worker "$DEVICE"
# Two GPUs and a plugin-enabled DEVICE built with --features gpu,nixl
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
