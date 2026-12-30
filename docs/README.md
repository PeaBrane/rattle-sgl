# Rattle-SGL documentation

The [server](reactor.md) schedules inference and owns KV pages. The
[agent harness](../native/agent/README.md) manages conversations and tool
calls. Either can run with a different client or provider. Together they
communicate over streaming Chat Completions.

## Get started

| Goal | First step | Next step |
| --- | --- | --- |
| Try chat | [Nemotron on ZeroGPU](https://huggingface.co/spaces/PeaBrane/rattle-sgl) | [Tools, thinking, limits and Lite](../demo/README.md) |
| Run the agent with an existing endpoint | [Build the CLI and turn controller](../native/agent/README.md#run) | [Steer, stop and branch](../native/agent/README.md#limits-and-guarantees) |
| Test a server without weights | [Build the checked host](build.md#local-build) | [Stream from a mock worker](../README.md#stream-a-request-on-linux) |
| Serve Qwen3-0.6B | [Start a GPU worker](device.md#qwen3-06b-on-linux) | [Add HTTP and gRPC](native.md#run-one-model) or [connect an agent](agents.md) |
| Test GPU execution | [Build the Rust Qwen3 worker](device.md#python-free-qwen-worker) | [Run the two-batch pipeline](device.md#two-batches-in-flight) and [check parity](device.md#reproduce-the-checks) |
| Update an older installation | [Retired Python server and replacement commands](http.md) | [Token protocol and cancellation](reactor.md) |

## Choose a serving mode

- **Cache and schedule.** [Admission under pressure](pressure.md) covers FIFO
  and bounded backfill. [HiCache](hicache.md) moves pages between GPU and host
  memory and can import pages from a peer.
- **Split prefill and decode.** [Split serving](disagg.md) describes the
  two-GPU and cross-process paths, cache placement and transfer fences.
- **Route requests.** Use [a local radix index per frontend](local-index.md)
  or [register with Dynamo](dynamo.md) and [publish KV events](kv-events.md).
  A router hint still needs worker validation.
- **Change execution.** [Speculative decoding](spec-native.md) and
  [two-rank dispatch](tp_native.md) have separate worker contracts. See
  [rank coordination](ranks.md) for the CPU wire test and historical hardware exercise.

Each guide states its tested configurations. Enabling every option together
is outside the available evidence.

## Check the evidence

| Question | Where to look |
| --- | --- |
| What do the proofs cover? | [Scheduler invariants](../notes/scheduler.md), [agent and worker protocols](../notes/protocols.md), [negative proof tests](build.md#replay-negative-controls) |
| What runs in CI? | [CPU jobs](build.md#continuous-integration), [adversarial histories](regressions.md), [agent replay](../native/agent/README.md#cpu-replay) |
| Which performance results are comparable? | [Recorded runs](../notes/measurements.md), [SGLang comparison procedure](benchmark.md), [radix microbenchmark](radix.md) |
| Which architecture tests use synthetic weights? | [Model blocks](blocks.md), [hybrid TP2](hybrid-lab.md), [MLA](mla.md) |
| What remains open? | [Roadmap](../notes/roadmap.md) and [upstream design references](../notes/upstream.md) |
