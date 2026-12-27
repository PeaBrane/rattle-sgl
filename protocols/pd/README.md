# Prefill → decode handoff

This standalone controller tests one slot. For concurrent serving use
[the integrated host](../../docs/disagg.md). The slot's source is the prefill worker's
transfer pin, its destination the decode worker's reserved pages. Other
references, including scheduler and cache pins, have their own lifetime.

## Private pipe

Send one decimal `op generation request attempt` line. Receive
`phase generation request attempt changed release_src release_dst grant`.
The returned key identifies the slot after the step. Flags are 0 or 1.
Use [Handoff.step](client.py) and apply each effect once before issuing the
next command. There is no initialization line. EOF closes the process.

| Phase | Source held | Destination held |
| --- | --- | --- |
| 0 IDLE, 6 RETRYABLE, 7 RETIRED | No | No |
| 1 COPYING, 2 DRAIN_COPY, 3 READY | Yes | Yes |
| 4 DECODING, 5 DRAIN_DECODE | No | Yes |

* **1 BEGIN** reserves both pins and enters COPYING from an unpinned phase.
  Use positive u64 fields, a strictly larger generation and attempt 1.
  A retry from RETRYABLE keeps the generation and request and increments
  the attempt by exactly one. Neither counter can wrap.
* **2 COPIED** confirms that all writes have stopped. A successful copy in
  COPYING becomes READY. In DRAIN_COPY it acknowledges quiescence even if
  the destination was never populated. The slot retires and releases both pins.
* **3 INSTALL** acknowledges validated destination contents in READY.
  It releases the source and grants decode ownership in DECODING.
* **4 DONE** retires DECODING or DRAIN_DECODE after all destination users
  stop. It releases the destination.
* **5 CANCEL** moves COPYING or DECODING to its drain phase without freeing
  anything. It retires READY (release both) or RETRYABLE (no pins).
* **6 FAIL** confirms a failed copy or validation with **all** access
  quiescent. COPYING and READY release both and become RETRYABLE.
  DRAIN_COPY releases both and retires.

Other inputs, including duplicate acknowledgments and wrong keys, preserve
the slot with all flags clear. CANCEL targets one attempt. For request-wide
cancellation the owner must serialize retries and cancel the current key.

## What is checked

[The total Rattle transitions](src/handoff.rt) have no caller preconditions.
AnTT checks fresh and retry eligibility, the per-phase transition table,
key fencing, strict progress of (generation, attempt, phase) on changes,
and release exactly when each phase interval is exited. Only a matching
install from READY can grant decode. A cancelled copy cannot enter READY.
Per-key monotonicity prevents re-entering either pin interval and repeating
a grant. These are per-step contracts. [Replay](replay.py) separately tests
the Rust-dialect pipe and Python adapter across event sequences, including
all 6⁵ five-command suffixes, duplicate and late callbacks, retries and
u64 boundaries.

The owner must bind each key to one immutable page mapping and payload,
keep each slot exclusive, validate the contents, and report truthful fences.
A timeout or missed ACK cannot certify quiescence. A partially dispatched
copy needs a fence covering every possible writer before FAIL. READY
assumes no more writes, including during install validation. On a lost
pipe reply, quarantine the slot. Process restart requires external fencing
of the old incarnation and all its events. No durability, transport,
multi-rank drain, eventual progress, CUDA or allocator proof is claimed.

The drain split follows [TokenSpeed's transfer hold](https://github.com/lightseekorg/tokenspeed/blob/618fe9d4fd13372fcd72357798655a75fcbf218d/tokenspeed-scheduler/csrc/fsm/pd_states.h#L108-L120)
and [SGLang's deferred release](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/disaggregation/decode.py#L3123-L3129).
[Dynamo's dispatch handling](https://github.com/ai-dynamo/dynamo/blob/cd28951461be19b7e391188499ccd7318649d023/lib/router/host/src/prefill_router/handoff.rs#L357-L402)
motivates distinguishing a confirmed refusal from ambiguous delivery.

## Reproduce

Use a fresh scratch checkout with the [pinned Linux toolchain](../../docs/build.md).
From this repository on the worker, run

```sh
run=$(mktemp -d)
.venv/bin/python -m protocols.pd.controls "$RATTLE/rattle" "$run/pd"
.venv/bin/python -m protocols.pd.replay "$run/pd/sgl"
```

[Controls](controls.py) creates `pilot/pd` inside the scratch checkout.
It checks the executable against its verdict, injects premature cancellation
release, stale acceptance, duplicate grant and unsafe retry separately,
requires each named proof failure, then restores and compares the binary.
The resulting `sgl` is the isolated handoff helper used by the replay.
