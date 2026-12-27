# TP2 plan gate

One rank-zero controller serializes the two ranks' messages. Each plan has
one immutable ordered list of collectives, one decision and a fence before
the next plan. This is a separate checked binary from the scheduler. A
scheduler ticket and all referenced pages stay reserved through the joint
completion or cancellation boundary.

## Contract with the runtime

Start one `Leader(binary, epoch)` per two-rank group. Use a fresh positive
64-bit epoch after replacing a group. Each `Plan(epoch, seq, tag, count)` has
a consecutive sequence starting at one and positive tag and collective
count. All fields are unsigned 64-bit integers. Sequence exhaustion stops
admission. The caller must establish exact agreement on the descriptor
before either rank acknowledges it. This includes the batch, page tables,
tickets, participant group, ordered operations, shapes and dtypes. A tag
alone cannot establish equality.

| Call | When the gate accepts |
| --- | --- |
| `propose(p)` | Rank zero submits the next sequence in this epoch after both previous releases. |
| `ready(p, rank)` | The rank agrees to an open, uncancelled plan for the first time. |
| `launch(p, rank, i)` | Both are ready at ordinal i, or the peer has already started i. The latter case stays enabled after cancellation. |
| `done(p, rank, i)` | Both have a launch permit and this rank has synchronized its work. The second distinct completion advances the common ordinal. |
| `cancel(p)` | Rank zero requests cancellation of an open plan. A new ordinal cannot start. |
| `finish(p)` | Rank zero decides at a common boundary. Commit requires every ordinal complete. A pending cancellation yields abort, including before the first permit or after final completion. |
| `release(p, rank)` | The rank acknowledges the shared decision once it has been applied. Both acknowledgements are necessary for the next proposal. |

`propose`, `cancel` and `finish` default to rank zero. Rejections leave state
unchanged. Accepted operations return true, except `finish`, which returns
`"commit"` or `"abort"` once and otherwise returns `None`. Ordinals start at
zero. `decision(p)` recovers a missed decision until the next proposal.
`snapshot()` reports the active plan, joint ordinal, both phases, cancellation
and decision. Phases 0 through 4 mean unprepared, ready, permitted,
synchronized and released. The private pipe takes an epoch line, then
`op rank epoch seq tag count index` lines. Opcodes 0 through 6 follow the
table. Opcode 7 reads state.

A duplicate command never grants a second permit. If an acknowledgement
is lost, reconcile the snapshot with rank-local execution records keyed by
plan and ordinal. Repeat the message if still needed. A recorded permit
does not tell the caller whether the GPU actually launched. If that fact
is lost, fence the group and quarantine its pages. Do the same on a lost
controller, uncertain completion or rank failure. Closing the pipe never
authorizes a release. Before reusing resources, establish quiescence outside
the controller. A new epoch alone cannot stop an old writer.

## Checked properties and assumptions

[The Rattle transition](src/protocol.rt) is total. Its contracts specify the
result for proposals, stale messages, both leader operations, both member
orientations and foreign ranks using [the functional model](specs/Lib.antt).
Additional clauses enforce identity, a consecutive proposal after both
releases, the joint completion barrier, cancellation drain, terminal
decision stability and exclusion of an in-flight finish. Both ranks use the
same acknowledgement function with the sender first.

[The AnTT induction](proofs/Progress.antt) covers any trace of state-changing
member and leader operations on one installed plan. For n collectives,
at most **4n + 10** commands can change that cursor. The score counts four
units per completed ordinal, both phase numbers, the cancellation bit and
the presence of a decision. When the second completion resets phases 2 and
3 to 1 and 1, the ordinal increase still adds one net unit. Rejected messages
stutter and consume no units. This bound excludes the proposal, retries,
time spent in collective calls and work on later plans.

Progress depends on healthy participants, fair scheduling, eventual
delivery or retry of enabled operations, matching collective participation
and terminating GPU work. A lost rank can block forever. A cancelled plan
can still require the peer to launch and both ranks to drain **one**
collective. There is no timeout-based success.

The Rust-dialect pipe, Python adapter, message authentication, epoch
allocation, exact descriptor comparison, actual GPU completion reports,
application of a decision, scheduler integration and safe recovery from
crashes are outside these functional proofs. There is no election,
persistent consensus log or proof of NCCL or CUDA.

## Reproduce

Use the [pinned Linux toolchain](../../docs/build.md). From the repository
root, stage this crate alone in a fresh upstream checkout. The two binaries
share the Bazel target name `sgl`, so keep their package directories distinct.

```sh
set -eu
pkg="$UPSTREAM/rattle/pilot/ranks"
mkdir -p "$UPSTREAM/rattle/pilot"
mkdir "$pkg"
cp -R protocols/ranks/BUILD.bazel protocols/ranks/src protocols/ranks/specs protocols/ranks/proofs "$pkg/"
(
    cd "$UPSTREAM/rattle"
    bazel build '--remote_download_regex=.*\.verdict$' //pilot/ranks:sgl
    cmp bazel-bin/pilot/ranks/sgl.verdict bazel-bin/pilot/ranks/sgl
)
.venv/bin/python protocols/ranks/replay.py "$UPSTREAM/rattle/bazel-bin/pilot/ranks/sgl"
```

[Replay](replay.py) enumerates all reachable states of an independent
set-of-acknowledgements model for one, two and three collectives. It replays
a shortest path to each state, checks every enabled edge, retries each edge
and injects invalid commands, stale identities and out-of-order ordinals.
It also holds back one peer through cancellation and exercises unsigned
64-bit limits. The checked run covered 180 states and 249 enabled edges.
The finite tests complement the unbounded trace theorem.

For negative controls change one condition in a disposable copy of
`src/protocol.rt` at a time. Require a theorem rejection at the listed goal,
then restore and check the original executable and verdict again.

| Injected bug | Expected proof failure |
| --- | --- |
| In `same`, accept a larger tag with `old.2 <= p.2` | `protocol-same / returns-clause-identity` |
| In `ack`, require no cancellation even when the peer already launched | `protocol-ack / returns-clause-drain` |
| In `close`, change the first rank's `>= 2` check to `> 2` | `protocol-close / returns-then-s-clause-idle` |
| In `installable`, accept the second phase with `s.2 <= 4` | `protocol-installable / returns-clause-fenced` |

## Design references

SGLang [dispatches ordered input and retains a common suffix across a
pause](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/managers/scheduler.py#L2813-L2848).
Its [draft-worker seed broadcast](https://github.com/sgl-project/sglang/blob/f40cdd99eb14733b0b65590749e1bb29c13fdd84/python/sglang/srt/managers/tp_worker.py#L405-L418)
illustrates why an unrelated world rank must never be required to join.
The gate fixes the participant set to the same two ranks for the entire
epoch. TokenSpeed's [mirrored rank event comparison](https://github.com/lightseekorg/tokenspeed/blob/618fe9d4fd13372fcd72357798655a75fcbf218d/tokenspeed-scheduler/tests/cpp/test_closed_loop_random.cpp#L307-L315)
motivates comparing the ordered state after every operation, including
rejected inputs.
