# Roadmap for the server and agent harness

The [serving stack](../README.md#serving-paths) and [agent CLI](../native/agent/README.md)
can run separately. They connect through streaming Chat Completions.
The server owns the lifetime of each request and its KV pages. The agent
owns the conversation, tool calls and which attempt may publish. Each
component has its own checked transitions and integration tests. A proof
connecting their histories across HTTP remains open.

The [public chat](https://huggingface.co/spaces/PeaBrane/rattle-sgl)
runs Nemotron 3 Nano 30B on shared ZeroGPU with a single active turn.
The separate Lite Space serves Qwen3-0.6B. Both use the checked
single-lane scheduler from the original release. Nemotron uses the
[shared harness](../demo/README.md#shared-harness) in a separate process.
The Space adapter handles GPU grants and the browser carries chat history.
The separate L4 benchmarks use a private loopback client and exit after
each run. Their timings do not describe the public service.

The [token server](../docs/reactor.md) runs the request registry,
HTTP loop, bounded streams, scheduler, page tables and dispatch together.
The Rust dialect connects the formal decisions to the registry and pool.
The [Dynamo Rust frontend](../docs/native.md) adds HTTP, tokenization and
OpenEngine gRPC to that executable. The [Qwen3-0.6B worker](../docs/device.md#python-free-qwen-worker)
owns CUDA buffers, cuBLAS projections and graph replay directly in Rust.
It can accept a second batch while waiting
for the first event.
The [scheduler contracts](scheduler.md) and
[protocol controllers](protocols.md) cover specific transitions.
The [upstream review](upstream.md) records design choices and potential
native transport libraries.

The target is an end-to-end serving path that runs without Python. Keep a
checked Rattle executable in charge of admission, scheduling, request and
cache lifetimes, handoffs, speculative commits, routing and publication.
Use ordinary Rust libraries for HTTP, gRPC, templates, tokenization, parsing
and instrumentation. Keep PyTorch as an independent reference for model
execution. Prefer existing kernels and native bindings to project-specific
C++. The measure of progress is how many
decisions on one real request preserve the same checked invariant.

## Migration priorities

1. Prove that the [host](../docs/reactor.md) passes a consistent row,
   generation, page table and quiescence certificate between checked
   transitions. Extend the integrated modes to work together, starting
   with cross-device and tiered page ownership.
2. Connect the per-frontend index to checked forwarding and cancellation
   lifetimes. Keep the worker authoritative. Let Rattle decide which text
   and tool deltas can be published while Rust libraries handle parsing
   and incremental detokenization.

The order of preference for orchestration is checked Rattle, then native
Rust. Keep Python for reference models, tests, benchmarks and demos.

## Current checkpoint

The [native executor](../docs/device.md) now owns the device protocol,
packing, CUDA fences, tier copies, speculative scrubs and local NIXL
transfers. The Rust backend owns the Qwen3 weights and KV allocations
in eight worker modes. Both hosted models and the local chat client
load that crate as a shared library. Nemotron runs a single sequence per
pass with a fresh hybrid cache. TP2 currently exercises synthetic shards.
The current
row proof connects reservation, growth by one page, dispatch, Stop and
late retirement without intervening peer changes. Extending that argument
to shared tables under concurrent edits remains open.

The integrated [split server](../docs/disagg.md) dispatches independent
prefill, decode and copy batches. See [migration notes](../docs/http.md)
for replacements for the Python server and single-request workers.
The [native Dynamo worker](../docs/dynamo.md) currently supports the
aggregated token host. That same host executable has separate native
modes for [HiCache](../docs/hicache.md), [speculation](../docs/spec-native.md)
and [two-rank dispatch](../docs/tp_native.md). Each Rust frontend can own
a [local Rattle index](../docs/local-index.md). The [Agents SDK](../docs/agents.md)
ran fixture tools against both ordinary and speculative private chat
endpoints. The two-rank controller ran synthetic Mamba, attention and
expert layers on two GPUs.
These configurations have separate evidence. Combining them safely and
moving more of the service into checked Rattle remain open.

The sections below distinguish demonstrated configurations from open extensions.

## 1. Single-device serving and hybrid state

Extend the checked contracts through HTTP lifetimes, async transport
and dispatch. Check the existing standard library and AnTT hooks
before adding custom infrastructure. Preserve the transcript runner as a
differential test during migration. Keep device kernels behind a narrow
worker interface. Check their results against independent references and
verify the control protocol that determines when their outputs are safe
to use. Proving the CUDA kernels is outside this roadmap.

Connect the capacity proof to an invariant over the actual page forest.
Show that every outstanding reservation can find a free or evictable
page. Prove a decreasing bound on older work ahead of an accepted
request under fair scheduling, finite demand and eventual forward
acknowledgements. Before overcommitting, bound retractions and prevent
them from repeatedly undoing the last progress of an older request.
Exercise repeated prompts, exact fits, saturated queues and cancellation
while transfers are in flight.

The [DeepSeek-V3 attention test](../docs/mla.md) covers chunking, forks
and decode with a packed compressed vector and rotary key. The
[GPU fixtures](../docs/blocks.md) now cover selected MLA transfers, YaRN,
GQA, FP8, Gated DeltaNet, sparse indexing and expert dispatch. Carry
the tested layouts through real checkpoint loading and compare generation
against each model's reference implementation.

Target the text path of [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)
with real weights. Pair full-attention KV pages with immutable recurrent
checkpoints. At a fork, choose the longest prefix recoverable for **all**
layers along the same token lineage. Either resume the consistent pair or
replay from a common earlier point. Bound replay only under explicit
checkpoint retention. For append-only continuation with the terminal
checkpoint and corresponding KV retained, test full reuse.

For asynchronous GPU and CPU tiers, distinguish in-flight copies from
durable replicas. Retain the source pin until acknowledgement. Exercise
late copy completion, cancellation, eviction and generation reuse on
hardware. Compare resumed logits against cold execution on the same fork.

## 2. Two-way tensor parallelism

Use one authoritative leader and versioned batch plans. Require both
ranks to execute the same collective sequence. Retire a cancellation at
an agreed boundary, with no early reuse. Inject duplicated messages,
reordering and delayed ranks. Prove safety separately from progress,
which needs healthy ranks, eventual delivery or retries, fair scheduling
and terminating device work and collectives.

## 3. Replicas and routing

The [local index](../docs/local-index.md) uses static membership, worker
epochs and periodic snapshots. It scores queue pressure and estimated
GPU and CPU prefix hits. Each frontend now keeps one compressed radix
tree. In [peer mode](../docs/hicache.md#peer-kv-pulls), a busy donor can
send CPU pages directly to a less loaded worker. A failed fetch falls
back to local service. Replicas can disagree without blocking each
other. No remote indexer is required. Compare routing decisions with
Dynamo on identical traces if useful. Treat events as hints. The serving
worker must revalidate a hit even after lost, stale, duplicated or
reordered events. Test eventual convergence after traffic stabilizes and
a complete reconciliation succeeds. Leave discovery, consensus and
remote pooling for a separate reliability target.

## 4. Separate prefill and decode workers

The [split host](../docs/disagg.md) now uses decode as the owner of
published pages. It requests missing history on demand before prefill
and transfers the computed suffix back. [Cross-process serving](../docs/disagg.md#cross-process-peer-hicache)
accepts peer HiCache pages from either host arena, restores D-local
pages and writes back completed pages under independent leases. The
two workers share logical page numbers and one scheduler. Independent
allocators, late reassignment of decode, direct remote host-to-VRAM
transfer and multi-host P/D remain open.

Fence cross-worker transfers with request and allocation generations. Establish a
single commit point for ownership and require an acknowledgement before
recycling pages. Cancel on both sides of that boundary. Model the smallest
interleavings, replay counterexamples deterministically and inject real
transfer failures before publishing a live demo.

Extend greedy speculation to learned drafts and exercise rollback
with exactly-once commit. Report reduced models or synthetic
weights as architecture exercises. Reserve model-serving claims for
validated real weights. For every milestone keep the reference workload,
offered load, output checks and control run together and publish the
regressions alongside any gains.
