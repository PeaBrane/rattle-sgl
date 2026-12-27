# Upstream decisions for online serving

See [validation](protocols.md) for results from this engine.

- **Handoff.** [SGLang transfer](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/disaggregation/common/conn.py#L1828-L1862)
  and [Dynamo refusal handling](https://github.com/ai-dynamo/dynamo/blob/cd28951461be19b7e391188499ccd7318649d023/lib/router/host/src/prefill_router/handoff.rs#L357-L402)
  motivate separating definite refusal from an ambiguous outcome. Stop publication,
  drain the writer, then release the generation. A timeout cannot establish quiescence.
- **HiCache.** TokenSpeed tests [late writes](https://github.com/lightseekorg/tokenspeed/blob/618fe9d4fd13372fcd72357798655a75fcbf218d/test/runtime/test_l2_layerwise_fences.py#L802-L826)
  and [cancel between acknowledgements](https://github.com/lightseekorg/tokenspeed/blob/618fe9d4fd13372fcd72357798655a75fcbf218d/tokenspeed-scheduler/tests/cpp/test_cache_coordinator_write_back.cpp#L2357-L2394).
  Pin both endpoints and publish after completion. Future recurrent tiers need joint
  checkpoint tests with delayed restoration and [graph replay](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/test/registered/radix_cache/unified_radix_tree/test_unified_radix_cache_kl_hybrid_bitexact.py#L355-L400).
- **Speculation.** [SGLang release](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/mem_cache/common.py#L694-L706)
  and [TokenSpeed capacity](https://github.com/lightseekorg/tokenspeed/blob/618fe9d4fd13372fcd72357798655a75fcbf218d/tokenspeed-scheduler/tests/cpp/test_capacity_model.cpp#L367-L401)
  motivate reserving the physical draft extent near a stop. The correction or
  bonus remains pending. Sampling would also need [proposal probabilities](https://github.com/lightseekorg/tokenspeed/blob/618fe9d4fd13372fcd72357798655a75fcbf218d/test/runtime/test_dflash_pd_handoff.py#L90-L145).
- **Routing.** Dynamo tests [sequence recovery](https://github.com/ai-dynamo/dynamo/blob/cd28951461be19b7e391188499ccd7318649d023/lib/router/state-sync/src/indexer/recovery/worker_query.rs#L2760-L2842)
  and [tier extension](https://github.com/ai-dynamo/dynamo/blob/cd28951461be19b7e391188499ccd7318649d023/lib/router/kv-indexer/src/lower_tier.rs#L2347-L2398).
  Each frontend indexes contiguous paths and refreshes after gaps. The worker checks
  residency again. [AISim's replay](https://github.com/ai-dynamo/aisim/blob/949b38b8f17999ed6500f7d28f9a3559e76ec530/crates/core/src/replay/core/round_robin.rs#L948-L1078)
  inspired pressure and stickiness tests. An old queue sample can miss an in-flight admission.
- **Rank ownership.** [Rattle cancellation](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/tests/programs/cancel/src/main.rt#L43-L83)
  illustrates staging across a suspension. An authoritative leader also needs joint
  agreement before exposing TP results. A bound on cursor changes says nothing about
  wall time spent waiting for a rank or a collective.

## Native transport candidates

[Dynamo](../docs/dynamo.md) registers the integrated host using the Rust
[engine trait and push publisher](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/backends/common/src/engine.rs#L521-L545).
Its [stock SGLang adapter](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/backends/sglang/src/client.rs#L452-L524)
expects SGLang-specific gRPC discovery, health, streaming generation and abort.

[by77er's gRPC module](https://github.com/by77er/rattle-grpc/blob/99f48c537af30e918253f0de53945f9ee8620215/MODULE.bazel#L13-L63)
pins async, H2, transport and service against our compiler generation.
Try these in an isolated Bazel root. The [generator](https://github.com/by77er/rattle-grpc/blob/99f48c537af30e918253f0de53945f9ee8620215/codegen/model.py#L129-L157)
checks proto3 across the descriptor closure. The SGLang [custom options](https://github.com/sgl-project/sglang/blob/9667988e9cc9a99292d92855cec271c454431d4d/proto/sglang/json/v1/options.proto#L9-L13)
import the proto2 descriptor schema. Dropping custom annotations would require
descriptor and wire conformance checks. Also test an admitted prefill frame
before rendezvous. [Dynamo waits for headers](https://github.com/ai-dynamo/dynamo/blob/96860ccd59476b3531cde661bd4e381aab0fd16f/lib/backends/sglang/src/engine.rs#L527-L540)
and [the Rattle exchange](https://github.com/by77er/rattle-grpc/blob/99f48c537af30e918253f0de53945f9ee8620215/server/src/exchange.rt#L120-L140)
may wait for reply bytes.

[Async task cancellation](https://github.com/by77er/rattle-async/blob/b3e9dbb2e6fc472162be2df2112baa20f6716a5a/SPEC.md#L63-L76)
allows the current poll to complete. A reset must still reach the scheduler
owner and drain outstanding work. [OMNET's HTTP response](https://github.com/omnet-systems/rattle-http/blob/6c23467c26f3a3f2fb08fbca547ec0ecce0e388e/src/response.rt#L218-L243)
buffers for Content-Length. Streaming SSE needs bounded incremental writes.
[Daniel Morris's simulator](https://github.com/danieljohnmorris/rattle-async/blob/865e87cb3e71e3528260af290c93e3061da754b5/tests/test_six_modes.rt#L364-L465)
is promising for partition and reset tests. Check [its Bazel target](https://github.com/danieljohnmorris/rattle-async/blob/865e87cb3e71e3528260af290c93e3061da754b5/crates/sim/BUILD.bazel#L4-L16)
in a separate workspace since both async projects use the same module name.
These Rattle transport candidates have only been reviewed at source level here.

## Rust frontend integration

- [Dynamo's engine trait](https://github.com/ai-dynamo/frontend-crates/blob/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f/server/src/engine.rs#L582-L617)
  accepts token prompts and returns an incremental stream with a cancellation
  token. The [server package](https://github.com/ai-dynamo/frontend-crates/blob/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f/server/Cargo.toml#L4-L22)
  is unpublished, so the adapter pins a Git commit. It can reuse the server's
  renderer, HTTP stack, incremental decoder and OpenEngine v1 RPCs.
- [SGLang's Rust detokenizer](https://github.com/sgl-project/sglang/blob/17ca05074e16ab2540d00dc42689120f82128a2a/rust/sglang-server/src/tokenizer_manager/detokenizer.rs#L1-L25)
  also uses Dynamo's decoder. The request identity must survive sharding.
  An index or hash used for routing cannot establish stream ownership.
- [TokenSpeed](https://github.com/lightseekorg/tokenspeed/blob/03e83fc1f2e598120666392e0149e6789629aea3/tokenspeed-engine/crates/ts-control/src/output.rs#L51-L65)
  distinguishes a device-ended row from the output commit and remembers
  aborts that precede registration. Here the private connection belongs to a
  single attempt. Cancellation races with connect, submission and subsequent
  reads. Dropping that connection lets the host fence outstanding work.
- A [normal Dynamo finish](https://github.com/ai-dynamo/frontend-crates/blob/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f/server/src/pipeline.rs#L548-L581)
  can finalize pending decoder and parser output. Explicit cancellation
  returns a stream error before that path. The upstream
  [active request map](https://github.com/ai-dynamo/frontend-crates/blob/32c372be5f69f1478ae6918ef7ed50a1a2cf9b3f/server/src/pipeline.rs#L108-L137)
  is keyed by public ID. Callers must keep IDs unique through final stream
  disposal and any outstanding aborts.
