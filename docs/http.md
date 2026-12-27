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
| Token streaming | `POST /generate/{id}` with a plain text output limit followed by input IDs |
| Stop a token stream | Close its socket or send `DELETE /generate/{id}` to the same host |
| Split prefill and decode | [`--serve-pd`](disagg.md) with `sgl-executor --mode pd` |
| GPU and CPU KV | [`--serve-hicache`](hicache.md) with `sgl-executor --mode tier` |
| Greedy speculative batches | [`--serve-spec`](spec-native.md) with `sgl-executor --mode spec` |
| Route by prefix | [One local index per frontend](local-index.md) |

The token port accepts up to 1,024 prompt and 128 output tokens. Generate
with a fresh positive numeric ID per host lifetime. Existing clients must
change their wire format. The host has no general cache flush or legacy
cancellation fence header. Stop suppresses future output commits. Previously
committed bytes can still arrive. Physical pages stay pinned until the last
matching completion confirms quiescence.

The [agent SDK example](agents.md) opts into `--qwen3-tools`, automatic
selection and non-strict definitions. The frontend cannot enforce required
or named selection, disable parallel calls or validate the argument schema.
Check the tool name, arguments, permissions and result IDs in your harness
before executing anything. Tool execution stays outside the server.

For remote validation use [the build guide](build.md) and a new output
directory per run. The split case uses two GPUs. The other device checks
below use one. Running them can incur compute charges.

```sh
modal run tools/validate.py --binary "$BINARY" --mode cpu --seeds 256 --out results/cpu
modal run tools/validate.py --binary "$BINARY" --mode gpu --out results/logits
modal run tools/validate.py --binary "$BINARY" --mode reactor --out results/aggregate
modal run tools/validate.py --binary "$BINARY" --mode split --out results/split
modal run tools/validate.py --binary "$BINARY" --mode tier-native --out results/tier
modal run tools/validate.py --binary "$BINARY" --mode spec-native --out results/spec
```

See [benchmark commands](benchmark.md) for current workloads and the
archived streaming comparison.
