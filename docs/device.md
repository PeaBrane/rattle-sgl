# Native device worker

The [Rattle token host](reactor.md) schedules requests and grants access to
logical KV pages. `sgl-executor` is its Rust device process. It packs batches,
runs the model, moves KV and acknowledges completion only after the
required device fence. All modes in the table use the [Rust model](#python-free-qwen-worker)
for BF16 Qwen3-0.6B. The executor has no Python dependency.

Choose a worker topology below. Each executor session pairs with one
host over trusted loopback. Peer modes also expose a separate private TCP
listener for raw KV.

## CPU quick start

From the repository root, build with Rust 1.90 or later and set `BINARY` to
the [checked host](build.md#local-build). Running `--model mock` needs no
Python, CUDA or NIXL. The optional regression uses the project's Python
environment to start the host and worker itself.

```sh
cargo build --release --locked --manifest-path native/executor/Cargo.toml
DEVICE="$PWD/native/executor/target/release/sgl-executor"
.venv/bin/python -B -m tests.native_device "$BINARY" "$DEVICE"
```

The default build supports checksums and real weights. For a checksum-only
build, add `--no-default-features`. Most [test launchers](../tests/executor.py)
use the release path above unless you pass an explicit worker path or set
`SGL_EXECUTOR`.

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
For the synthetic two-rank fixture, use [TP2](tp_native.md) with
`--mode tp`. The [architecture probes](blocks.md) also use the executor
and have separate test harnesses.

## Shared chat interface

The same crate produces `sgl-executor` and `libsgl_executor.so`. The
[local CLI and ZeroGPU clients](../demo/README.md#run-the-chat-lane-locally)
use the library because a GPU grant belongs to the host process. Its
[synchronous interface](../native/executor/src/bridge.rs) accepts one
scheduler plan at a time on the opening thread. Close with commit only
after the final ticket retires. Discard the file if export fails.

* Qwen opens the compute backend. It restores only the Rattle-authorized
  prefix from a session file, then exports the newly committed range.
* [Nemotron-H Nano 30B BF16](../native/executor/src/forward/nemo.rs)
  borrows the pinned checkpoint's 6,243 contiguous device tensors.
  The caller owns those allocations until close. Rust validates the
  tensor map and dispatches attention, Mamba2 and routed and shared experts.
  Each pass begins at zero with up to 1,024 tokens. Decode advances one
  token at a time. No scheduler prefix can restore convolution or recurrent
  state on its own, so a fresh pass always replays the full prompt.
  This backend supports the single chat lane only. The socket modes,
  graph replay, tiering, speculative verification and multi-rank
  checkpoint execution remain unavailable for Nemotron.

Run `.venv/bin/python -B -m tests.nemo_parity --report parity.json` on a
CUDA host with the pinned snapshot cached to compare native token IDs
against a separate BF16 Transformers process. The reference uses the
PyTorch Mamba implementation. The native scan uses the fused formulation,
so floating-point rounding and very small time steps can differ.

## Qwen3-0.6B on Linux

The default `native-gpu` feature supports compute, pipeline, spec, tier,
peer and the two [split roles](disagg.md#cross-process-peer-hicache)
over host-staged TCP. The `gpu` feature is a compatibility alias.
For model directories `--backend native` is optional. The Python
serving backend has been removed.

### Python-free Qwen worker

Set `MODEL` to a local, unsharded BF16 Qwen3-0.6B checkpoint with tied
embeddings. The [loader](../native/executor/src/forward/weights.rs) checks
configuration, tensor shapes and dtypes before allocating model tensors.
Execution needs an SM80 or newer CUDA device, the NVIDIA driver and
matching cuBLAS and NVRTC shared libraries (CUDA 12 or 13) on the loader path.

```sh
cargo build --locked --release --manifest-path native/executor/Cargo.toml
DEVICE="$PWD/native/executor/target/release/sgl-executor"
"$DEVICE" --model "$MODEL" --mode pipeline --port 9011
# In a second terminal
"$BINARY" --serve-pipeline 9010 9011
```

Use `--mode compute` with `--serve` for one batch at a time. Start the
host after the executor prints its port. The host listens for generation
once the device reports ready. The Rust [model](../native/executor/src/forward/model.rs)
runs all 28 layers using cuBLAS for projections and [NVRTC kernels](../native/executor/src/forward/kernels.cu)
for RoPE, paged attention and greedy selection. Decode graph warmup compares
replay against eager execution.

For two GPUs in one process, follow the [NIXL setup](../native/transfer/README.md)
and build the executor with `--features nixl`. Both registered pools remain
live until process exit, even on registration failure. Restart the worker
after any failed session.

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
.venv/bin/python -B -m tests.native_modes --binary "$BINARY" --worker "$DEVICE" \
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
The device link carries page and slot numbers. CUDA addresses stay inside
the executor.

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
  uses two pinned staging slots.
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
   token, position and physical slot arrays, page tables and
   logit indices. Reserved suffix pages stay outside the attention plan.
3. The model owns weights, fixed KV tensors, graph capture and launch.
   It submits a copy of greedy IDs to pinned memory on its explicit
   stream. The [native driver](../native/executor/src/forward/driver.rs)
   retains the pinned staging slot through the CUDA event and reads
   predictions only after completion.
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
temporaries alive after partial launches and join every auxiliary producer to the
reported stream. For PD the process retains both models through exit,
including on uncertain transfers. A timeout or lost connection cannot
establish quiescence. Never attach a replacement worker to the old pool.
The [row proofs](build.md#ordinary-row-lifecycle) rely
on the adapter and driver for truthful completion and physical quiescence.
CUDA, cuBLAS, UCX, NIXL and their bindings remain outside the proofs.

## Reproduce the checks

Exercise SGL3 cancellation, a blocked third batch, late receipts, slot
validation and a queued fork on CPU with the checked host and mock worker.
The same suite runs 46 seeded requests per mode through SGL2 and SGL3.
Forks span page and chunk boundaries, including a page completed in decode.
Each wave checks streamed IDs, tokens, prefix hits and resource retirement.

```sh
.venv/bin/python -B -m tests.pipeline --binary "$BINARY" --executor "$DEVICE"
```

For GPU checks, use a local checkpoint and the default release executor.
The reference tests need PyTorch and Transformers in the project environment.
The [direct wire check](../tests/gpu_correctness.py) compares the
executor's greedy IDs with uncached Transformers on each complete
prefix, including forks and reuse of dirty pages. It accepts up to 10%
ID mismatches only if each chosen ID is within 0.5 of the highest
reference logit. The logit differences come from Transformers.

The short chat probe checks both native modes with exact token equality.
Run the stress probe separately to investigate the
[known mismatch](#l4-results-and-limits).

```sh
.venv/bin/python -B -m tests.gpu_correctness "$MODEL" --worker "$DEVICE"
.venv/bin/python -B -m tests.runtime_gpu --binary "$BINARY" --model "$MODEL" \
    --chat --worker "$DEVICE" --out chat.json
.venv/bin/python -B -m tests.runtime_gpu --binary "$BINARY" --model "$MODEL" \
    --worker "$DEVICE" --out stress.json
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
fence and that the pipeline reached two outstanding replies. The native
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
`RATTLE` and `MODEL` outside the checkout. By default the test uses
`.venv/bin/python`. Set `PARITY_PYTHON` to an absolute interpreter path
to override it. Make the CUDA libraries available on the loader path.
From the repository root run `tools/ci_gpu.sh /path/to/new-output`.
It checks the host verdict, builds the executor and uses the local
snapshot offline. The native mode probe checks speculative acceptance,
rejection and Stop. It compares restored KV and subsequent cache hits to
a cold tier run and checks the tokens against the compute worker. The
chat probe checks serial and pipelined execution against both references.
The script keeps JSON reports locally. Actions prints the results and
removes the temporary directory. Add `--stress` to include the separate
strict probe with known drift below.

### L4 results and limits

These measurements predate removal of the optional PyTorch serving
backend. The current stress probe runs the Rust pipeline only and keeps
the independent Transformers reference.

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
mkdir -p results
.venv/bin/python -B -m tests.device_parity --binary "$BINARY" --worker "$DEVICE" \
    --model mock --mode compute --rounds 1 --report results/compute-mock.json
```

The [parity harness](../tests/device_parity.py) checks token IDs,
cancellation, recovery and drain. Repeat with `--mode tier`, `spec` or
`pd` and a fresh report. The CPU run holds a checksum worker reply
across Stop to check that pages remain pinned. For a local checkpoint, substitute
`--model "$MODEL"` and install Transformers for tokenization. Both runs
then use the Rust executor with fresh pools to test reproducibility
across schedules. Only compute times serial warm-prefix requests.

Eager PD with real weights uses two GPUs and a NIXL build. The
[split replay](disagg.md#two-l4-validation-with-the-rust-nixl-worker)
fixes the captured batches and compares every reply. The
[reuse tests](../notes/protocols.md#peer-and-split-reuse-checks) compare
lazy split with eager and cold controls and check peer transfers.
Historical [worker measurements](../notes/measurements.md#native-device-worker)
include comparisons with the retired Python implementation.
