# Build the server and agent controllers

Use the [local build](#local-build) for the server. The [agent CLI](../native/agent/README.md)
needs only the `agent` controller and a streaming Chat Completions endpoint.
You can build it without the server, CUDA or model weights.

## Continuous integration

[Serving CI](../.github/workflows/ci.yml) runs on pushes to `main` and pull
requests, skipping changes confined to the root README, `docs/` and `notes/`.
It uses standard Ubuntu x86-64 runners with read-only repository access.
No job calls Modal, downloads model weights, needs a GPU or deploys a Space.
Build products and reports stay on the disposable runner. Test output is
in the Actions log.

* The device job runs the CUDA driver double, transfer and protocol tests.
  A [PyO3 integration test](../tests/device_abi/check.py) loads the real Qwen
  launch code with simulated tensors and CUDA events. It holds the first
  fence through a second submission and checks ABI and graph rejection.
  The production NVRTC compiler path builds all seven Qwen kernels for
  SM80, SM89 and SM90 and checks the PTX parameter layouts. The job also
  checks native weights, graph layouts and Python-free linkage for both
  native and NIXL builds. A [CPU CUDA driver](../tests/native_abi/check.py)
  exercises native verification replay, mixed suffixes and scrub fences.
  Only the separate [manual L4 probe](device.md#manual-l4-probe)
  executes kernels on hardware.
* [Offline chat tests](../demo/README.md) check Markdown, the simulated
  visitor handshake, disconnects, recovery and the release allowlist.
  They cannot establish live visitor quota attribution.
* The end-to-end job checks [Rattle and AnTT formatting](#formatting)
  and verifies the host and all eight standalone protocol
  binaries against their Rattle verdicts. It runs the [CLI and stock Agents
  SDK](agents.md#run-both-clients-on-cpu) through the Rust frontend and a
  scripted device. It also checks the Space bridge and private provider
  with the pinned Nemotron template, including Stop, steering, late replies
  and tool failures. It checks speculative batch
  settlement and joint KV/recurrent checkpoint recovery on CPU.
  It exercises the scheduler and loopback HTTP server, holds real CPU
  worker replies across Stop, [queues a fork](../tests/pipeline.py) behind two
  outstanding batches, checks two seeded sets of serial and pipelined
  prefix forks against full token histories, compares the original four executor modes against their
  checksum references, rejects five replay corruptions, checks peer and
  lane interleavings, and drives the Rust frontend with and without
  tool parsing. It exercises local and remote CPU hits, a stalled CRTC
  lookup with a full queue and concurrent cancellations, worker restarts,
  a disconnect during a successful import, and lazy versus
  eager reverse copies. The [hardware checks](device.md#reproduce-the-checks)
  remain separate.

The [split probe](../tests/split_peer.py) checks exact token spans and caps
the number of worker batches per lane on its fixed serial trace. Fragmenting
a transfer can exceed the budget even if the output is identical. These
counts measure logical work. They say nothing about GPU launch times.

[Peer fault tests](../tests/peer_faults.py) run seeds 0–11. Each seed holds
a peer import and a decode restore or cross-worker copy. The test stops
one request, releases replies in a controlled order and checks the survivor
against cold recomputation. It drops GPU hits and retries both histories
with stale donor hints, then checks retirement and drain.

Nightly at 09:23 UTC and on manual dispatch, the same workflow adds
96 seeds starting at 96 times the workflow run number, an independent
prefill/decode diagnostic replay, and the [stock Dynamo test](dynamo.md#build-and-verify-on-linux)
with a mock device. A parallel job runs all [scheduler mutations](#replay-negative-controls)
and rechecks the restored binary. The checked job also breaks routing
cleanup, accepts an old agent generation and grants an unauthorized second
tool round in separate builds. Each mutation must fail its specific proof goal.

On a fresh Ubuntu 24.04 x86-64 runner with AVX2, Git, curl, rustup, uv,
Python 3.12, musl-tools and zstd, reproduce the scheduler and mock tests
with `tools/ci_checked.sh /path/to/new-output`. The script verifies
the toolchain pins below. For frontend dependencies and commands, see
[the frontend tests](native.md#run-the-cpu-test). Replace `N` with the seed
printed by a failing run to replay one schedule.

```bash
out=/path/to/new-output
.venv/bin/python -B -m tests.peer_faults "$out/checked/sgl" "$out/mock-executor" --start N --seeds 1
tools/ci_checked.sh /path/to/new-controls --mutations
```

## Local build

Run these commands from this repository with a prepared Rattle checkout. Both
scripts take the checkout path and a **new** output directory. The parent of
that directory must already exist. Neither script edits the upstream checkout.
Optionally set `RATTLE_CACHE_DIR` to an absolute, trusted Bazel cache directory
to reuse dependency downloads and build actions between trials. Leave it
unset for a cold build.

Build the optional protocol executables separately with the same pinned
toolchain. Select any subset by name. Preserve the matching `.verdict`
files beside the executables for validation.

```bash
RATTLE=/path/to/rattle-checkout
run=$(mktemp -d)
CONTROLLERS="$run/controllers"
tools/build_protocols.sh "$RATTLE" "$CONTROLLERS" pd hicache spec route ranks delta dsa agent
(cd "$CONTROLLERS" && sha256sum -c protocols.sha256)
```

The following scheduler build also produces the `sgl` executable used by
the original [protocol checks](../notes/protocols.md) and the newer
[architecture fixtures](blocks.md).

```bash
RATTLE=/path/to/rattle-checkout
run=$(mktemp -d)
tools/build.sh "$RATTLE" "$run/checked"
BINARY=$run/checked/sgl
(cd "$run/checked" && sha256sum -c outputs.sha256)
```

Use `$BINARY` for the [scheduler regressions](regressions.md) or the
[token service](reactor.md). The checked build and its smoke test need no GPU,
weights, Python environment, or cloud account.

## Prepare the toolchain

Use x86-64 Linux with AVX2, Bash 4.4 or newer, Git, GNU tar, GNU coreutils,
awk, diffutils and the upstream build dependencies. The reference environment
uses Rust 1.90.0 with the `x86_64-unknown-linux-musl` target, binutils,
`file`, musl-tools and zstd. Allow an executable temporary filesystem and
Bazel dependency downloads. Set `TMPDIR` to choose the scratch filesystem.

1. Check out [Rattle at 3237c149](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56).
   The repository root should contain both `rattle/` and `antt/`.
2. Put the [native Bazel 9.3.1 Linux executable](https://releases.bazel.build/9.3.1/release/bazel-9.3.1-linux-x86_64)
   on `PATH` as `bazel`. A Bazelisk launcher has a different digest.
3. Place the pinned compiler at `$RATTLE/rattle/build/rattle`. The reference
   build used this [unofficial compiler archive](https://github.com/CS21B043/rattle-bench/releases/download/rattle-3237c1496/rattle-3237c1496-x86_64-linux.tar.zst).
   If using it, check its SHA-256 before extracting and use the `rattle`
   executable one directory below the archive root.

| Input | Revision or SHA-256 |
| --- | --- |
| Rattle Git commit | `3237c1496bb7566637d2bacf51c67d8c984d4e56` |
| Bazel | `7f775b54bbec487efaf0f49ccda1d2ed02cd34f582edfdd6aeeec76e39ef585c` |
| Compiler archive | `05c736b843a8db2713e532f3c047bb35ba4d3f7d05e24341dc5c36dc4b74af8d` |
| Extracted compiler | `f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0` |

## Formatting

Build the two upstream formatters once on Linux with the
[pinned checkout](#prepare-the-toolchain) in `$RATTLE`.

```sh
(cd "$RATTLE/rattle" && bazel build //tools/format/cli:rattle_format)
rustup toolchain install 1.100.1 --profile minimal
RUSTUP_TOOLCHAIN=1.100.1 cargo build --locked --manifest-path "$RATTLE/antt/Cargo.toml" --bin antt
tools/format.sh "$RATTLE" --check
```

Use `--write` to apply the changes. CI runs the read-only check on
tracked `.rt` and `.antt` files, formatting shared modules once at their
canonical paths. The script formats temporary copies with the upstream
prelude so AnTT can resolve operator precedence. If a changed line is a
mutation target, update the exact match in `tools/mutations.sh` or
`tools/build_protocols.sh` and verify the intended proof still fails.

## What a successful build checks

[The build script](../tools/build.sh) archives the pinned upstream commit
into a fresh directory, copies this project's source, proofs and build rule
into `pilot/serving`, and verifies both executables and the exact
[`BUILD.bazel`](../BUILD.bazel) by digest. Review any rule change before
updating the digest. This check excludes unchecked targets, added axioms in
the rule and module exemptions. The script accepts no extra Bazel options.

Bazel builds `//pilot/serving:sgl` with a private output tree and requests
the intermediate verdict. Only after the executable matches `sgl.verdict`
byte for byte does the script run it. The smoke test submits a prompt in
two chunks, cancels an in-flight request and checks every reply, including
the final pool counters. The scheduler's total helpers have explicit
contracts. Rust-dialect orchestration and its IO still need behavioral tests.

### Ordinary row lifecycle

The same [row transitions](../src/row.rt) run in the pipe and HTTP hosts.
After [reservation and page growth](../src/ledger.rt), `row::issue`
checks the funded page count and submitted extent before assigning the next
ticket. A Stop uses `ledger::close` and leaves outstanding work pinned.
`row::complete` classifies the receipt, consumes the matching ticket and
decides token publication, terminal delivery and retirement together.
When a token would exceed the stream budget, the same receipt retires the
row. A matching receipt after Stop can release the row but cannot authorize
a token, a cache edge or a second terminal. An old ticket has no effect.

Two proof harnesses call the production functions. `row::admission_trace`
reserves a prefix that can include shared pages and grows its table by one
fresh private page. It checks that after cancellation the difference between
committed and pinned slots returns to its original value. Its inner trace,
`row::cancel_trace`, works on any funded row with a valid table. It issues
work, requests Stop, injects an older receipt and then delivers the matching
receipt twice. The intermediate assertions check that Stop keeps the ticket
and stale work cannot advance the prefix. Only the first matching receipt
retires the row, releasing one reference per table entry and the outstanding
reservation. The harnesses supply the receipts and exclude intervening peer
edits.

The host still selects the request, supplies its actual table and stream
credit, and authenticates physical quiescence. Under exclusive access to the
pool it installs newly authorized prefix edges before returning any retired
slots to the free list. It also appends tokens and writes stream frames.
These host actions, queue fairness, consistency across different rows and
eventual worker completion remain outside the row contracts. HiCache DMA
uses a separate page ticket and speculative rounds have their own commit
path.

Keep `inputs.sha256`, `outputs.sha256`, `sgl.verdict`, the build log and the
exit files with the executable. A failed run leaves its diagnostics in the
output directory. Choose another directory to retry.

## Replay negative controls

```bash
tools/mutations.sh "$RATTLE" "$run/controls"
```

[The mutation script](../tools/mutations.sh) builds and runs a clean baseline,
then applies each change separately in the temporary package. A mutation
passes only when Bazel exits 1 during theorem checking and the named
function and goal appear together in the diagnostic. A missing edit,
syntax error, wrong goal or unexpected success fails the run.

| Change | Expected function | Expected goal |
| --- | --- | --- |
| Reissue a busy pipeline slot | `graph_gate-grant` | `returns-clause-second` |
| Select the first prefill token instead of the last | `graph_gate-append` | `returns-clause-selection` |
| Replay a batch with unselected prefill inputs | `graph_gate-finish` | `returns-clause-eligible` |
| Accept another speculative launch ticket | `spec_gate-bind` | `returns-clause-identity` |
| Pack a write before the issued suffix | `packing-slot` | `returns-clause-span` |
| Permit a compute write to a page with another pin | `access-forward` | `returns-clause-exact` |
| Leave single-bypass credit available | `backfill-pick` | `returns-clause-spent` |
| Undercharge a bypass by the decode work | `backfill-metered` | `returns-clause-debit` |
| Ignore the detached spill row identity | `tier_gate-writeback` | `returns-clause-fenced` |
| Restore through the last token on decode | `tier_gate-onboard` | `returns-clause-accepted` |
| Allow short local append after a P chunk | `schedule-plan` | `returns-clause-append` |
| Skip the handoff after prefill-side work | `schedule-handover` | `returns-clause-queued` |
| Forward a final restore without a prediction | `schedule-handover` | `returns-clause-no_placeholder` |
| Publish an imported page after Stop | `peer_gate-settle` | `returns-clause-publication` |
| Leave a fetched page eligible for another pull | `peer_gate-consume` | `returns-clause-progress` |
| Prefill locally under decode pressure | `residency-choose` | `returns-then-delta-le16-clause-pressure_veto` |
| Ignore committed pages when testing capacity | `admit-reserve` | `returns-clause-sound` |
| Record the reservation result as if the shared credit were zero | `admit-reserve` | `returns-clause-decision` |
| Round the token count down to whole pages | `admit-needed` | `returns-clause-minimal` |
| Accept older completion tickets | `lifecycle-resolve` | `returns-clause-stale` |
| Accept a reply from the wrong split device | `handoff-ack` | `returns-clause-fence` |
| Omit the reverse copy in eager mode when decode completes a page | `handoff-ack` | `returns-clause-reverse` |
| Allow output after Stop | `stream_gate-transition` | `returns-clause-stopped` |
| Decide a second terminal on late acknowledgement | `stream_gate-settle` | `returns-clause-late` |
| Leave a pin count unchanged on success | `pages-pin` | `returns-clause-accepted` |
| Release without matching the outstanding ticket | `pages-release` | `returns-clause-fence` |
| Subtract a distinct pin while another reader holds the page | `pages-release` | `returns-clause-accepted` |
| Claim the selected victim has one pin, leaving the code unchanged | `pages-victim` and its caller `victim-claim` | `returns-clause-safe` and `returns-then-not-grow-clause-complete` respectively |
| Accept a reply from a different HiCache lane | `tier_gate-ack` | `returns-clause-fence` |
| Settle speculative output without quiescence | `spec_batch-settle` | `returns-clause-consume` |
| Claim an extra pin on table release | `pages-release_table` and its caller `ledger-retire` | `returns-clause-effect` and `returns-clause-charge` respectively |
| Count every released entry as a newly unpinned page, including shared pages | `ledger-close` | `returns-clause-unpinned` |
| Count dormant prefix pages as shared | `ledger-count_shared` | `loop-i-preserved` |
| Skip a prefix reference increment | `ledger-acquire` | `loop-i-preserved` |
| Discard outstanding reservations at admission | `ledger-reserve` | `returns-clause-charge` |
| Understate the new pin count | `ledger-grow` | `returns-clause-charge` |
| Leave unused demand charged on retirement | `ledger-retire` | `returns-clause-charge` |
| Forget an in-flight Stop | `ledger-close` | `returns-then-outstanding-clause-once` |
| Keep a spent ticket after retirement | `ledger-close` | `returns-clause-consumed` |
| Reissue the previous serial at dispatch | `row-issue` | `returns-clause-fresh` |
| Keep generating after stream credit runs out | `row-classify` | `returns-clause-more` |
| Advance the cache prefix on a late receipt after Stop | `row-complete` | `returns-clause-late` |
| Return a second terminal while retiring a stopped row | `row-complete` | `returns-clause-late` |
| Return failure for every admissible trajectory | `row-admission_trace` | `returns-clause-finishes` |
| Accept a stale suffix cleanup ticket | `ledger-retract` | `returns-clause-exact` |
| Return a suffix held by another reader | `ledger-last_readers` | `loop-i-preserved` |
| Fail to restore reservation credit after rollback | `ledger-retract` | `returns-clause-charge` |
| Accept another rank's control receipt | `rank_gate-receipt` | `returns-clause-identity` |
| Skip the wider cleanup after a late Stop | `spec_gate-phase` | `returns-clause-settle` |
| Skip the FIFO head | `admit-head` | `returns-clause-fifo` |
| Count a stale receipt as service | `stream_gate-stream_step` | `returns-clause-history` |
| Publish into a full queue | `stream_gate-stream_step` | `returns-clause-frames` |
| Overwrite the prediction during a copy | `handoff-receive` | `returns-clause-preserved` |
| Publish a stopped restore | `tier_gate-settle` | `returns-clause-cancelled` |
| Ignore rank disagreement on EOS | `rank_gate-resolve` | `returns-clause-prediction` |
| Ignore a speculative stop token | `spec_gate-resolve` | `returns-clause-stop` |

The script restores the original inputs, verifies their hashes, rebuilds,
repeats the smoke test and compares the resulting binary with the baseline
verdict. Only then does it publish `sgl` in the controls directory. Each
attempt has a separate log and Bazel exit file.
