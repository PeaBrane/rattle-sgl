# Roadmap for verified online serving

The [public chat](https://huggingface.co/spaces/PeaBrane/rattle-sgl)
runs Nemotron 3 Nano 30B on shared ZeroGPU with a single active turn.
The separate Lite Space serves Qwen3-0.6B. Both use the checked
single-lane configuration from the original release. The
[Space adapter](../demo/README.md) handles GPU grants and chat history.
The separate L4 benchmarks use a private loopback client and exit after
each run. Their timings do not describe the public service.

The [token server](../docs/reactor.md) runs the request registry,
HTTP loop, bounded streams, scheduler, page tables and dispatch together.
The Rust dialect connects the formal decisions to the registry and pool.
The [Dynamo Rust frontend](../docs/native.md) adds HTTP, tokenization and
OpenEngine gRPC to that executable. The separate asyncio adapter still
uses Python for HTTP, tokenization and the pipe driver. Torch and FlashInfer own the GPU kernels and
device buffers. The [scheduler contracts](scheduler.md) and
[five protocol controllers](protocols.md) cover specific transitions.
The [upstream review](upstream.md) records design choices and potential
native transport libraries.

The target is a serving control plane that runs without Python. Keep a
checked Rattle executable in charge of admission, scheduling, request and
cache lifetimes, handoffs, speculative commits, routing and publication.
Use ordinary Rust libraries for HTTP, gRPC, templates, tokenization, parsing
and instrumentation. Keep PyTorch as a replaceable worker that owns its
tensors, allocator, streams and graphs. Prefer existing kernels and native
bindings to project-specific C++. The measure of progress is how many
decisions on one real request preserve the same checked invariant.

## Migration priorities

1. Integrate optional modes in the [Rattle host](../docs/reactor.md).
   Start with concurrent prefill, transfer and decode. Keep the old
   single-slot workers as references while testing the same native loop
   with controlled checksum devices and CUDA. Admit unrelated work
   during HiCache copies, with separate residency, eviction and pins for
   the host and device pools. Have Rattle retire each transfer ticket.
   For speculation, commit a verified batch once and promote only its
   accepted KV span. Discard the suffix before exposing tokens or tools.
2. Move event reconciliation, replica state, request ownership and
   cancellation forwarding into each Rattle frontend. Keep the worker
   authoritative. Connect the checked rank protocol to batch dispatch and
   retirement. Let Rattle decide which text and tool deltas can be published
   while Rust libraries handle parsing and incremental detokenization.

The order of preference for orchestration is checked Rattle, then native
Rust. Keep Python for model plugins and test orchestration.

## Current checkpoint

The integrated [split server](../docs/disagg.md) dispatches independent
prefill, decode and copy batches. The original single-request Qwen
configurations remain available as references for prefill/decode,
asynchronous host copies and greedy n-gram speculation.
The [native Dynamo worker](../docs/dynamo.md) currently supports the
integrated, aggregated token host. Connecting the other modes to this
same host and proving their shared retirement conditions remains open. A separate
mini-router uses a local index at each frontend. An unmodified Agents SDK
executes fixture tools against the private chat endpoint. The two-rank
controller has run with synthetic Mamba, attention and expert layers.
These configurations have separate evidence. Combining them safely and
moving more of the service into checked Rattle remain open.

The following are longer-term targets.

## 1. Single-device serving and hybrid state

Move the HTTP lifecycle, async transport and dispatch state machine into
Rattle incrementally. Check the existing standard library and AnTT hooks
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
and decode with a packed compressed vector and rotary key. Extend it to
transfers and recovery. Prioritize configurable MoE routing, MLA with
YaRN, GQA normalization and partial rotary embeddings, and blockwise FP8.
Follow with Gated DeltaNet, expert-parallel dispatch and combine, and
sparse attention with explicit indexer lineage. Keep the checked layout,
ownership and publication decisions separate from trusted kernel execution.
Each model needs its own evidence for loading and generation.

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

Start with static membership, per-worker incarnation IDs and sticky
fallback. Route by queue pressure and estimated GPU and CPU prefix hits.
Each frontend replica keeps its own local index, populated by worker
events and periodic reconciliation. Replicas can disagree without blocking
each other. No remote indexer is required. Compare routing decisions with
Dynamo on identical traces if useful. Treat events as hints. The serving
worker must revalidate a hit even after lost, stale, duplicated or
reordered events. Test eventual convergence after traffic stabilizes and
a complete reconciliation succeeds. Leave discovery, consensus and
remote pooling for a separate reliability target.

## 4. Separate prefill and decode workers

Fence transfers with request and allocation generations. Establish a
single commit point for ownership and require an acknowledgement before
recycling pages. Cancel on both sides of that boundary. Model the smallest
interleavings, replay counterexamples deterministically and inject real
transfer failures before publishing a live demo.

Stretch goals include speculative or DFlash rollback with exactly-once
commit and a mixture-of-experts path. Report reduced models or synthetic
weights as architecture exercises. Reserve model-serving claims for
validated real weights. For every milestone keep the reference workload,
offered load, output checks and control run together and publish the
regressions alongside any gains.
