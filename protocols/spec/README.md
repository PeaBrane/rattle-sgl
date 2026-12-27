# Greedy speculative verification

The checked executable decides a single in-flight round. A caller supplies a
linear draft and the target model's greedy predictions. For example, a draft
of `[40, 41, 42]` and target predictions `[40, 41, 99, 43]` publish
`[40, 41, 99]`. Only the first two draft positions have reusable KV. The
prediction after the mismatch is irrelevant because its context is wrong.

## Contract

[The total Rattle functions](src/transaction.rt) check admission, cancellation,
the verification loop and retirement. [The loop invariant](proofs/Invariants.antt)
ties the entire emitted prefix to both input lists at each iteration.

For a successful launch let `b` be the previously committed KV length, `p`
the positive number of pending input tokens and `n` the draft length. The
caller reserves the absolute KV range `[b, b+p+n)`. Let `a` be the number of
accepted draft tokens.

* Admission requires an idle slot, a strictly increasing ticket, at most
  256 drafts, space for one extra output token in the budget, and an end
  offset representable in 64 bits. Refusal leaves the ticket state unchanged.
* On commit, 0 ≤ a ≤ n. The first `a` tokens match. If a < n, the next two
  tokens differ. The output equals the first `a+1` target predictions,
  including exactly one correction or bonus. Even an empty draft works.
* Keep `b+p+a` KV positions. The rejected suffix contains exactly `n−a`
  positions. The last output token still needs a forward pass. For a 16-token
  page, keeping 15 of 17 positions invalidates two slots on two different
  pages, with just one whole page outside the retained range.
* A matching cancellation marks the round. Completion then keeps `b`,
  discards every staged position and publishes nothing. A stale completion
  leaves the live flag unchanged and has no output.

A commit requires a live matching ticket and clears the live flag. Cancellation
followed by acknowledgement also clears it. The ticket high water mark
survives both. Reopening requires a larger ticket, so replay cannot commit
again. A valid, uncancelled round publishes once if a well-formed matching
completion arrives. This argument composes the checked transitions under
the single-owner assumptions below. It does not guarantee delivery to a
client across a pipe failure or process restart.

## Trusted caller and wire format

Use [Verifier](adapter.py) over a private pipe. Serialize operations and
use fresh tickets across all requests in one process. IDs and lengths are
unsigned 64-bit decimals, tokens are unsigned 32-bit decimals, and lines
are whitespace-separated. The Rust-dialect [driver](src/main.rt) keeps
the launch metadata and draft unchanged until retirement. Only a successful
begin may replace them. Its framing and state wiring are covered by replay.

| Input | Reply |
| --- | --- |
| `B ticket base pending remaining [draft ...]` | `1` accepted, `0` refused |
| `C ticket` | `1` first live cancellation, `0` otherwise |
| `D ticket [target ...]` | `commit keep accepted tokens...`, `cancel base 0`, `invalid 0 0` or `stale 0 0` |

Send `D` only after device synchronization. Supply exactly `n+1` predictions
in causal order, starting at the last pending input. A cancelled operation
can drain with no predictions. Ignore the extent on `stale` and `invalid`.
An invalid target length leaves the operation pending for a corrected
completion or cancellation. A cancellation alone never frees the reservation.

The caller must truncate drafts **before** the first EOS and to less than
the remaining budget. The correction or bonus can be EOS and the stream
owner suppresses it. Do not use this protocol for grammar stops or stop
strings that could terminate inside an accepted span. The executor must
associate the exact predictions and private reservation with the ticket,
protect old KV and any shared pages, and invalidate the rejected suffix
before reuse. See [integrated speculative serving](../../docs/spec-native.md).
The separation of reserved and committed lengths follows
[SGLang's speculative allocation and commit](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/managers/req.py#L320-L359).

The proof concerns the decision and the extent in token positions. It
assumes correct greedy predictions and leaves GPU writes, page reclamation,
stream synchronization, request lifetime and actual client delivery to the
caller. Sampling, DFlash drafting and recurrent-state rollback are outside
this verifier.

## Build and replay

Use [the pinned Linux toolchain](../../docs/build.md) from the repository
root. The replay uses only the Python standard library.

```bash
run=$(mktemp -d)
tools/build_protocols.sh "$RATTLE" "$run/checked" spec
.venv/bin/python -m protocols.spec.replay "$run/checked/spec"
protocols/spec/controls.sh "$RATTLE" "$run/negative"
```

[Replay](replay.py) covers all 2,730 pairs of binary drafts of length zero
through five and corresponding target vectors. It permutes cancellation,
two competing replies, a short reply, an old completion and a future
cancellation in 720 orders. It also exercises busy launch replacement,
ticket exhaustion, budget and overflow guards, maximum width, and retained
extents immediately before, on and after a page boundary.

[Negative controls](controls.sh) require the expected theorem failure for
each independent fault and the original binary digest after restoration.

| Deliberate fault | Required failed clause |
| --- | --- |
| Allow reissuing the last ticket | `begin.fresh` |
| Retain all draft KV after rejection | `finish.rollback` |
| Emit a mismatched draft token | `verify.output` |
| Ignore a live cancellation | `finish.cancelled` |
