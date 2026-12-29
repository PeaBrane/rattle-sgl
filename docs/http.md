# Migrating from the Python HTTP server

Use the [Rattle token host](reactor.md) with a matching model worker.
For text, add the [Rust frontend](native.md) or register the
[Rust worker](dynamo.md) with Dynamo. The old Python HTTP process,
single-request controllers and their launch flags have been retired.
The [last revision with that server](https://github.com/PeaBrane/rattle-sgl/blob/d48929c69fb98c3bea5c328ccdfd61cf4f8d0abf/docs/http.md)
preserves the earlier interface and commands.

| Previous use | Current entry point |
| --- | --- |
| Mock or greedy Qwen3-0.6B | [Rust executor](device.md) and `sgl --serve` |
| OpenAI completions and chat | [Rust frontend](native.md) with a tokenizer directory |
| Token streaming | [`POST /generate/{id}`](reactor.md#run-on-linux) with an output limit followed by input IDs |
| Stop a token stream | Close its socket or send `DELETE /generate/{id}` to the same host |
| Split prefill and decode | [`--serve-pd`](disagg.md) with `sgl-executor --mode pd`. Use `--serve-pd-eager` to opt into eager reverse copies. |
| GPU and CPU KV | [`--serve-hicache`](hicache.md) with `sgl-executor --mode tier` |
| Peer KV pulls | [`--serve-peer`](hicache.md#peer-kv-pulls) with `sgl-executor --mode peer` on a trusted private network |
| Peer KV with separate prefill and decode processes | [`--serve-split-peer`](disagg.md#cross-process-peer-hicache) with `--mode prefill` and `--mode decode` |
| Greedy speculative batches | [`--serve-spec`](spec-native.md) with `sgl-executor --mode spec` |
| Route by prefix | [One CRTC index per indexed frontend](local-index.md) |

Clients must adopt the [token wire format and lifetime IDs](reactor.md#run-on-linux).
For peer routing, the Rust frontend forwards a bounded advisory range and
the full prompt over the private token wire. The Rattle hosts retain the
cache grants and request lifecycle. See [peer routing](local-index.md#peer-routing).
The legacy cache-flush endpoint and cancellation fence header are retired.
See the [host's Stop and retirement contract](reactor.md#decisions-and-assumptions)
and the [agent guide](agents.md) for the independent CLI and Agents SDK examples.

For remote validation use [the build guide](build.md) and a new output
directory per run. The split case uses two GPUs. Each other GPU check
uses one. These commands can incur compute charges.

```sh
modal run tools/validate.py --binary "$BINARY" --mode cpu --seeds 256 --out results/cpu
modal run tools/validate.py --binary "$BINARY" --mode gpu --out results/logits
modal run tools/validate.py --binary "$BINARY" --mode spec-native --out results/spec
```

See the [aggregate](reactor.md#reproduce), [split](disagg.md#integrated-host),
[tier](hicache.md#integrated-host) and [speculative](spec-native.md#run-and-check)
guides for mode-specific checks. See [benchmark commands](benchmark.md)
for current workloads and the archived streaming comparison.
