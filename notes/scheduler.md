# What the scheduler guarantees

The Rattle binary uses two dialects. The total functions have contracts
checked by Rattle and AnTT. The Rust-dialect event loop and cache implement
the calling protocol. Their composition needs tests and review.

The [token host](../docs/reactor.md) runs the shared scheduler for aggregate,
split, tiered, peer, speculative and TP2 serving. Each worker mode has its
own [protocol and integration evidence](protocols.md). The scheduler's
invariants concern inference requests and KV lifetimes. The optional
[agent harness](../native/agent/README.md) has its own controller and uses
the serving frontend over HTTP.

| Checked function | Guarantee | Obligation of its caller |
| --- | --- | --- |
| `admit::needed`, `reserve` | Minimal page count, exact capacity test with credit and no overbooking in the arithmetic | Count only distinct pinned pages already covered by the pool |
| `admit::reserve_prefix`, `consume` | An idle pool admits a fitting request. An accepted prefix charges unpinned hits plus future suffix demand. Allocating a reserved page trades one unit of future demand for one pin. | Track the true pinned count, overlap and remaining suffixes. Establish that an available unpinned slot is free or reclaimable. |
| `pages::pin`, `release` | Exact reference update and distinct-pin delta. Release rejects unequal tickets without changing references. | Supply a coherent initial count, the actual table and live ticket. Acknowledgement must cover every user. Zero on both sides means the request was idle. |
| `pages::release_table` | Preflight rejects aliases, invalid pages and unequal tickets without changing any reference. Success decrements each member once, preserves every nonmember and accounts for the last reader. | Pass the complete owning table once. A copied table with a reused ticket could consume another reader. |
| `ledger::reserve` | Measure overlap on the real reference slice. Pin exactly the distinct prefix members and charge demand less the already pinned overlap, within capacity. | Bind the table to the requested prefix, supply the true demand and install the admitted row. |
| [`backfill::pick`, `metered`](../src/backfill.rt) | Try the head first. A successful successor reservation consumes the head's single bypass or debits its work budget. Rejection preserves pins, commitments and credit. | Preserve the actual waiting head and next entry across retries. Supply their true demands, page tables and the successor's prompt and output limits. |
| `ledger::grow` | Append exactly one previously unpinned page to the actual row, keeping commitments fixed. Preserve valid table membership and the remaining demand of peers. | Use the owning row and demand. Detach any old radix entry before allocation. |
| `ledger::close` | Decide the first Stop once. Retain issued work or immediately retire an idle row. A matching terminal receipt consumes the ticket and releases the table and its unused suffix together. A stopped row makes no second terminal decision. | Select the actual admitted row, authenticate the terminal receipt and physical quiescence, then apply the decision and update the free list. |
| `row::issue` | Check a live funded extent and bind the next serial to an idle row. | Preserve the global serial frontier, table identity and demand. |
| `row::complete` | Classify an ordinary receipt, fence publication and consume the ticket. A late reply cannot install a prefix, publish a token or repeat a terminal. When a token would overflow the stream, the row retires on that receipt. | Authenticate the device, keep the same row, table and extent and supply accurate stream credit. Apply each returned decision once. |
| `ledger::retract` | For a matching nonzero ticket, check the cleared interval against the page geometry and release exactly the single-reader suffix. Commitments stay fixed while the removed pins become future demand. | Authenticate the cleanup grant, private ownership and quiescence. Truncate the table and return those pages to the free list once. |
| [`victim::claim`](../src/victim.rt) | Check a free candidate or select an unpinned leaf with a stable LRU tie break, then grow the funded table and pin that slot | Keep free list, parent links, timestamps and child counts consistent. Unlink the old identity before another lookup. |
| `prefix::matches` | Exact page key, parent, offset and room for a final prompt token | Publish immutable completed pages only, never alias a private suffix |
| `lifecycle::resolve` | Reject stale tickets and suppress emission on cancellation or EOS | Use unique nonzero tickets and match the request ID |
| `stream_gate::settle` | Compose ticket resolution and publication. A matching late completion after Stop returns retirement code 3 with no output or second terminal. A stale completion returns 5 with no effects. | The same request supplies the current ticket, cancellation bit, final chunk and stable stream credit. Apply each returned action once. |
| `stream_gate::stop` | Decide a terminal only for a live request and retain an outstanding ticket | Supply true liveness and keep that ticket's pages pinned until physical completion |
| [`schedule::next`](../src/schedule.rt) | Exclude stopped and in-flight rows. Select ordinary forward, split compute or copy, tier compute or copy, peer fetch, or idle. Enforce the pressure veto on short local extensions. | Supply the true lane configuration, cursor, next-page presence and queue state. Dispatch only the selected action. |
| [`residency::finish`](../src/residency.rt) | A stale pull leaves both slot and ticket intact. A cancelled pull drains without making the prefill image readable. | Map the ticket back to the same pinned table entry. Bind every allocation to a fresh generation. Wait for device quiescence. |
| [`peer_gate::settle`](../src/peer_gate.rt) | Require matching row, lane, destination and generation. On Stop or a lost directory race, discard the incoming image. Stop keeps the ticket for retirement. | Bind the directory entry to the exact tokens and model, supply a truthful copy result, and install the image only on acceptance. |
| `lifecycle::chunk`, `progress::advance` | Positive bounded work and strict decrease of pending inputs plus remaining outputs | Feed the accepted span and implement the returned transition |
| `drain::count` | Termination and exact number of successful service steps in the model below | Keep a positive budget fixed and continue service |

## Progress and capacity

The shared dispatcher can ask a peer for each offered page at most once
per hint. [`consume`](../src/peer_gate.rt) advances the lower bound past
the requested page. The caller keeps the remaining suffix or drops the
hint. If the imported page is evicted before restore, local computation
can proceed without another fetch of that page. This bound depends on
the caller never reinstalling a consumed hint. It gives no network
latency bound.

[`cancel_pull_trace`](../src/residency.rt) connects the actual pull,
Stop, completion and ledger release functions for an admitted row.
It starts with a funded table and a pinned decode-only page. It assumes
the supplied slot belongs to that table and that other requests leave
the represented state unchanged during the trace. Tests exercise
competing readers. The trace proof covers a single cancellation history.

For p positive pending inputs after reuse, b positive tokens per chunk
and g positive requested outputs, the checked loop takes
⌊(p − 1) / b⌋ + g forwards. The last prefill samples the first output.
A sampled final token never needs a slot. Early stopping or cancellation
can shorten service. The loop models one request with the same chunk and
advance functions used by the server. It does not model the whole queue.

The pool records distinct pinned pages plus each active request's
still-unallocated demand. The [checked transitions](../src/ledger.rt)
preserve the following accounting relations from coherent inputs.
An admission adds its full demand less overlap with **already pinned**
prefix pages. A dormant hit saves computation but uses capacity. Growing
an active table trades one reserved page for a pin. The proof counts
occupied physical slots independently of the number of readers. It
preserves the difference between that count and the recorded pin count.
An initially correct count therefore stays correct across these calls.
Rejection leaves both counters and all reference counts unchanged.
The reverse lookup used for duplicate detection is scratch space.

### A request across scheduler turns

[Dispatch](../src/row.rt) and the live [Stop and completion
gate](../src/stream_gate.rt) establish the same [step relation](../specs/History.antt).
For an ordinary row, let **W = stored − ready + (outputs left − 1)**,
or zero after retirement. A continuing receipt pays for exactly the
input positions it processed, even when the server appends a token.
A stale receipt pays nothing. Dispatch and unrelated turns can leave
the projection unchanged.

[History.compose](../proofs/History.antt) uses induction on any finite
sequence satisfying that relation. Terminal and retirement counts telescope
to the changes in their respective flags. Neither can exceed one. In a
suffix starting closed, no step publishes. Accepted completions plus final
W cannot exceed initial W. Starting open with positive W, reaching that
many accepted completions implies exactly one terminal and one retirement.
Early Stop or EOS can retire the row sooner. The bound excludes time
spent waiting for the next valid receipt.

The caller must project the same row throughout, keep peer turns from
changing it, report the true queue occupancy and authenticate receipts.
The proof covers commit decisions. A previously committed frame can still
arrive after Stop. Speculative settlement uses a separate contract.

### From admission to the last pin

The [funding predicate](../specs/Lib.antt) relates a row's page count
and demand to the pool's distinct pins, commitments and capacity.
Admission establishes it. Growth preserves it and extends the table.
Speculative retraction preserves funding for the retained length. The
caller must actually truncate the table after a successful retraction.
Release also requires distinct, in-range members with positive references
and a scratch index sized to the pool.

The host passes the admitted row's cancellation bit and ticket by mutable
reference to `ledger::close`. These states distinguish an idle request
from a spent one, even though both have ticket zero.

| Entry state | Stop | Terminal receipt matching a nonzero ticket |
| --- | --- | --- |
| Open, idle | Decide terminal and release | Reject |
| Open, issued | Decide terminal and retain every pin and reservation | Decide terminal and release |
| Stopped, issued | Reject | Release silently |
| Closed, spent | Reject | Reject |

Successful release sets the bit and clears the ticket in the same
transition as the reference and debt updates. A rejected event leaves
all of those fields unchanged. For example, two readers can own the
same page with a reference count of two. After one reader retires, the
page still has a positive count. Checking only the table would allow a
second release to steal the remaining pin. The spent row rejects it.

The [composition proofs](../src/row.rt) call the production transitions.
One starts with a funded row. The other reserves a possibly shared prefix
and grows one private page before dispatch. Both cover Stop followed by
an old, a matching and a duplicate receipt. The latter trace restores the
original difference between commitments and pins. These traces exclude
intervening peer changes and assume the matching receipt arrives.

A [two-row trace](../src/peer_trace.rt) allows a specific peer edit.
With one-token pages, a funded writer holds an immutable prefix page and
one private page. After Stop, a second row reserves the same prefix, grows
a fresh page and issues work. The late acknowledgement releases the
writer's private page and leaves one reader of the prefix. Replaying it
against the peer preserves its ticket, cursor, pins and remaining budget.
This trace assumes space for the peer, two fresh serials and the specified
starting references. Arbitrary peer interleavings still require a proof
that the pool and all row projections stay coherent.

The Rust-dialect caller selects the row and keeps its page table coherent.
In the same exclusive turn it installs authorized edges after logical
release and before returning pages to the free list. No observer or
allocator may run in that interval. Intermediate PD and HiCache receipts
and speculative settlement have separate gates. Their composition across
requests and physical quiescence remain outside this proof.

The following liveness argument still depends on the caller. A table's locked
prefix includes its ancestors, so a pinned descendant cannot trap an
unpinned ancestor. In a finite acyclic cache, if a reserved allocation
needs eviction, an unpinned leaf is available. Two cold writers can run
independently. Only the first acknowledged identical edge is published.

The default [FIFO policy](../src/admit.rt) considers only the head.
The retry proof counts active rows because a shared page can remain
pinned when one reader retires. Given valid prefix membership, a fitting
head and coherent accounting when the last row retires, a failed retry
after retirement leaves a strictly smaller, positive active count. The
caller must retry that head on subsequent turns.

The [opt-in policies](../docs/pressure.md) use `--backfill` for one bypass
or `--backfill-work N` for a fixed positive budget. The latter debits the
immediate successor's prompt length plus its output limit minus one. A
successor must fit the remaining work budget as well as its full KV
reservation. The debit stands after cancellation. The [waiting-history
lemmas](../proofs/History.antt) bound bypass count and added work over
finite histories. They bound service already delivered by the initial
work ahead plus the bypass allowance. The caller must track the same
waiting head and account for all older work and accepted receipts. The
[CPU replay](../tests/backfill.py) compares completion rounds under all
three policies with the same mock worker.

Eventual admission needs consistent page and queue accounting, finite
valid demands, available tickets, fair retries and lane dispatch, and
eventual delivery of completion receipts. An in-flight cancellation keeps
its pins until matching physical quiescence is reported. Work that never
completes can therefore block progress. The history bounds apply to
accounted work over finite traces. Whole-server liveness and numerical
correctness remain open.

## Validation record

The [Linux verdict step at `987dba0`](https://github.com/PeaBrane/rattle-sgl/actions/runs/52423884485/job/162166413510)
checked the host and seven protocol binaries at Rattle `3237c1496`.
That build's obligations cover two overlapping tables through grant, private
growth and release, leaf selection and pinning, one head's bypass decision,
split cost comparison and local or peer cost arithmetic. The same step ran
the full-pool Stop case, FIFO and bypass transcripts, and placement reversals
on CPU. Clocks, queue identity, polling, the global radix forest and
physical device quiescence remain caller responsibilities. The later
finite waiting-history lemmas and metered policy have their own
[reproduction instructions](../docs/pressure.md#reproducing-the-checks).

The concurrent host at `a2544e5` passed Rattle `3237c1496`. The executable
and verdict matched at SHA-256
`6dd69cf69c099c29eeeccd2597f1efc4cff1823eb209eb593d9c658bb7c93eec`.
Forty CPU peer histories rejected 320 stale or crossed receipts. The same
host passed 432 bounded fork histories and 32 randomized histories. Held
copy tests observed unrelated requests finishing during a pending transfer.

The seven added [mutation checks](../docs/build.md#replay-negative-controls)
failed at their named obligations. Two separate probes changed the
induction conclusion to two retirements and replaced the stale ticket
with the peer's current ticket. Both failed at the affected proofs.
Restoring the original inputs reproduced the same executable. Private
evidence is in `control/swarm10/{proof10D,negative10A,negative10B}` and
`2026/December/26/rattle-sgl-20261226-worklog.md`.

The [live row and composition proofs](../docs/build.md) passed with
Rattle `3237c1496`. In `formal9D` and `formal9E` the executable matched
its verdict byte for byte at SHA-256
`d6b72c12e05a66a6ee294496a8af530619f3d3205d09cc491cc6cf9defb98e42`.
The five new negative controls in `tools/mutations.sh` failed on the
intended clauses, including a change that makes the admission trace
always return false. Restoring the source restored the original binary.
The checked Linux host passed 432 bounded fork histories, seeds 0–31
and a mock HTTP run with 138 terminals, 131 cancellations and seven stale
replies. No pins, commitments or outstanding requests remained.

The x86-64 Linux host with checked row closure matched its Rattle verdict at
SHA-256 `f70596b3cea926c57941e82b51b06b3ced6407aee7ce5af719b46e19cf308960`.
The checker rejected both new [negative controls](../docs/build.md).
Forgetting an in-flight Stop broke `once`. Keeping a spent ticket broke
`consumed`. The restored executable was byte-identical. This run covered
only the two new mutations.

On that executable, [CPU replay](../docs/regressions.md) passed 432 fork
histories and seeds 0–31. The [HTTP test](../tests/reactor.py) stopped a
row sharing 17 pages with a peer after chunked prefill. Stale and crossed
receipts preserved 19 pinned pages and 20 committed slots. The matching
receipt released the private page and one unused reservation. The peer
and a successor reusing the storage both matched independent checksums.
All seven invalid replies across the test were counted as stale. Final
pin, commitment and in-flight counts were zero.

### Admission readiness

The Linux host with admission readiness matched its Rattle verdict at
SHA-256 `7b7ece0e5d38cc1524c409569d41619ee8e1d0991d6981a96210178e372aa090`.
It passed 432 fork histories, seeds 0–1023, 682 speculative pairs and
120 event orders. The [reactor test](../tests/reactor.py) held a batch
across drain and confirmed readiness and routing both refused new work.
A separate build changed only the lifetime ID cap to two. After two
admissions, generation, readiness and routing all returned 503 while
metrics and cache snapshots remained readable. This checks the cutoff
logic at a reduced limit. Readiness and the socket loop remain tested
Rust-dialect code.

### Combined host and speculative retirement

The combined Linux host in `modesProof6` matched its Rattle verdict at
SHA-256 `50c69db49ee446f603b40c3dbc61673ce3193218a3cd3cf35e5557c0ea84dfbe`.
`modesCPU6` ran that executable on 432 bounded fork histories and seeds
0–1023. It also checked 682 speculative pairs and 120 event orders,
mixed-worker startup, idle and in-flight cancellation, and a live rollback
with a shared prefix. The native speculative fault test rejected 18 bad
frames. The two-rank test rejected 25. Both ended with zero pins and
commitments. [Hardware](../docs/tp_native.md) and [GPU cleanup](../docs/spec-native.md)
tests exercise specific model paths. These checks do not prove the entire
request loop or physical completion.

`modesNeg6` rejected all 24 [deliberate changes](../docs/build.md)
at the expected proof goals. Adding one to the claimed table-release
pin count failed both the release postcondition and the retirement
accounting proof that uses it. Restoring the sources reproduced the
same binary byte for byte.

### Earlier builds

The asynchronous HiCache and speculative settlement build in `comboPins2`
has SHA-256
`d717400c4b965551039a45f7e78f951aae8a5ffda5eed524615e0aaa2c33e59b`.
The binary matched its Rattle verdict. The checker rejected all 13
[mutations](../docs/build.md) at their designated proof goals, including
a crossed copy reply and settlement without quiescence. Restoring the
sources reproduced the binary. The separate speculative verifier had
SHA-256 `b43bcaa213d1da599fab50a8ac07e8dd3bf5ee9ecad45d06ab53a3a555397e7b`.

`comboCPU4` passed 432 bounded fork histories and seeds 0–255, mixed
worker startup rejection, CPU cache pressure, 682 speculative draft and
target pairs and 120 event orders. A previous fixture assumed one timed
socket read would return a full header. The corrected fixture reads the
entire frame. The same host ran the [tier](../docs/hicache.md),
[split](../docs/disagg.md) and [speculative](https://github.com/PeaBrane/rattle-sgl/blob/d48929c69fb98c3bea5c328ccdfd61cf4f8d0abf/docs/speculative.md)
device checks. The worker, wire adapter and host application of verified
decisions remain trusted.

The [split host](../docs/disagg.md) build
`33f805863b22fcc89caf94f910cea997057951291eede99df639199a48b8cd6c`
passed the restored-verdict check after 11 rejected mutations, including
wrong-lane completion and missing reverse mirroring. In CPU tests,
prefill, decode and a forward transfer were simultaneously outstanding
on different requests. Three stale acknowledgements left ownership
unchanged. An issued copy retained pins after cancellation. A queued
copy could be cancelled before submission. Two ready prefill replies
fed a single forward copy batch. All 11 checksum requests
matched private recomputation with zero final pins or reservations.
These tests exercise the scheduler glue that supplies the checked
decisions with the correct fields.

The build with SHA-256
`e8b1dde61406583f14cde9301478016d0920fa735d1b899c98a0dcb651c5dc08`
rejected nine mutations and reproduced the original verdict after restoration.
In the [loopback test](../tests/reactor.py), two requests held nine shared
prefix pages and one private page each. A crossed reply left all eleven
pages pinned. The cancelled request's matching reply reduced the count to
ten. A duplicate left ten and the survivor's completion reduced it to zero.
The survivor matched isolated recomputation. These were CPU tests. The
[L4 result](../docs/reactor.md) belongs to the preceding build.

The initial checked executable SHA-256 was
`13549379109a425bbdf684854af687531f0bb112ccb3765b53f90015196acc1c`.
Its verdict matched byte for byte on x86-64 Linux. The CPU suite passed
24 fixed histories, seeds 0–255 and the loopback HTTP smoke. One four-page
fixture served two concurrent three-page demands sharing two pinned pages.
Broken isolated contracts or implementations for capacity, ticket, prefix,
pin, eviction and progress checks were rejected. See the
[replayable subset](../docs/build.md).

The L4 worker matched all 30 greedy choices against BF16 Transformers
eager attention. Worst centered relative L2 logit error was 0.03577
(rounded up). This small suite exercises forks, page reuse, graph replay
and changing row order. It does not establish arbitrary output equivalence.

The subsequent build adds packed token input and checks the admission
and allocation accounting above. Its SHA-256 is
`89d679250cc4eae063fabb47091fe96ab45e2d1eca2e11215c1d2f266e9490b9`.
The checked verdict matched. The same 24 fixed histories, seeds 0–1023,
432 bounded publication races and HTTP smoke passed. The command stream can carry arbitrary token
bytes including embedded newlines. Each binary header specifies the exact
token count. This pipe is private to the trusted driver. The standalone
mutation runner rejected all five changes at their specified proof goals.
The restored build reproduced the integrated executable byte for byte.

Use the [build instructions](../docs/build.md) and [scheduler
regressions](../docs/regressions.md) to check the current revision.
