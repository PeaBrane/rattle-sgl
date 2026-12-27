# Two-rank inference with a checked plan controller

This hardware test connects the Rattle [scheduler](../src/main.rt) and
[plan controller](../protocols/ranks/src/protocol.rt) to two CUDA workers.
It uses the [synthetic Nemotron-H slice](hybrid-lab.md), including real
Mamba2, paged attention and expert kernels. The public chat is independent.

## Run

Use two visible L4 GPUs with CUDA profiling enabled, the
`lmsysorg/sglang:v0.5.6.post2` image, the Linux scheduler at `./sgl` and the
separately built controller at `./ranks`. Use a clean results directory.

```sh
torchrun --standalone --nproc-per-node=2 -m tests.ranks ./sgl ./ranks
```

Require exit zero. Rank zero checks both reports after they are written.
To recheck collected reports without CUDA, run
`.venv/bin/python -m tests.ranks --check results` in this checkout.
Keep `ranks-0.json`, `ranks-1.json`, the command receipt and both binary
identities together. A partial report leaves the run unverified.

## Execution

[Team](../serving/ranks.py) allows one in-flight batch. Rank zero owns
both Rattle processes. Only rank zero obtains the rows and tickets, polls
cancellation and completes the scheduler. The ranks compare the full rows,
including page paths, and ordered operation descriptors over a trusted Gloo
group. Each proposal carries the group incarnation, monotone sequence, a
64-bit tag derived from this descriptor and the operation count. The tag
is diagnostic. Agreement uses exact content. A deployment must supply a
fresh incarnation for a new group. The isolated test uses incarnation 2.

Every reduction and gather checks both actual operands against the proposal,
including role, shape, device, contiguity and dtype. The controller must
permit both launches at that index. Each rank enqueues NCCL work, waits for
it and synchronizes CUDA before acknowledging completion. Both completions
are required to advance. A cancellation observed between enqueue and
acknowledgement still drains that collective. The controller then aborts
at the common boundary. The caller cancels the whole batch in this test.

Both ranks agree on the decision and, for commit, on the output tokens
before rank zero completes the scheduler tickets. Both acknowledge the
resulting events before a new plan is allowed. The test injects stale,
duplicate, nonleader and out-of-order messages directly at the leader's
controller pipe while valid traffic traverses the real process group.
Two additional negative cases omit the gather output on one or both
ranks. Operand agreement rejects these before NCCL dispatch, including
when both ranks make the same mistake.

## Evidence

The test exercises the following schedule in order.

| Plans | Request | Expected result |
| --- | --- | --- |
| 1 | Cold prefill, cancel before launch | No model collective, no emission or published page |
| 2 | Reuse the ID, cancel after both ranks enqueue the attention reduction | Drain two reductions, skip the remaining four operations, retire without output |
| 3–5 | Reuse the ID with a different 147-token prompt | Process 128 and 19 tokens, then decode one token |
| 6–7 | Two forks reusing the 128-token prefix | Process both suffixes and decode, verify 256 total scheduler hits |
| 8 | Rank one supplies the wrong hidden width | Reject before NCCL, keep the page pinned and refuse another plan |

The two cancellations are cold. The harness drops the resulting staged
recurrent state and checks that no page becomes a scheduler cache hit.
Each committed plan compares full visible KV, convolution and recurrent
state, routing, residuals and logits against unsharded recomputation with
the [hybrid test tolerances](hybrid-lab.md#evidence-and-limits).

The reports retain observed kernel names, grid and block when available,
and per-rank input bytes from actual tensors. For B requests and T input
tokens each full plan must show five NCCL sums of B × T × 2688 BF16 values
and one gather of B × 65536 BF16 values per rank, in that order. The
checker expects 27 reductions and five gathers per rank across plans 1–7.
An initial NCCL barrier warms the communicator outside the plan traces.
Control traffic uses Gloo. No CUDA fallback counts as kernel evidence.

## Boundary

The CPU group follows SGLang's [rank-wide agreement on preparation errors](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/managers/scheduler.py#L3034-L3064)
and [common scheduling boundaries](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/managers/scheduler.py#L2813-L2847).
This integration serializes every permit and completion for observability.
It measures correctness only.

Python owns transport, descriptor construction, CUDA calls, reference
checks and the binding of acknowledgements to ranks. Gloo object messages
require trusted peers. Progress assumes healthy participants, delivery,
fair servicing and terminating GPU work and collectives. A rank or transport
failure can stall until timeout. An escaping error fences the team and
requires discarding the group, scheduler and worker state together. Recovery
across crashes, arbitrary reordering on the transport, consensus, overlapping
batches, individual request cancellation inside a batch and production
checkpoint loading are outside this test. The controller's proof does not
cover the transport, model or GPU kernels.
