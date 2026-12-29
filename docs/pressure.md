# Admission and routing under pressure

## Who owns a shared page?

Suppose A holds pages 3 and 8 with a write outstanding. Stop suppresses
A's output. B pins the same immutable prefix on 3 and grows a private
suffix on 11. A's late completion may return 8 and its unused reservation.
It must leave 3 usable by B. A duplicate completion may release nothing.

[Shared.antt](../proofs/Shared.antt) models two arbitrary tables, including
partial overlap. Each table has unique, referenced entries. Each common
entry needs at least two references. The grant, growth and release lemmas
compose in `fork_close`. The [ledger](../src/ledger.rt) carries the surviving
reader through close and accounts for suffix capacity separately. To carry
both reservations through release, start with a truthful occupied count
and enough aggregate credit to fund **both** missing suffixes. Checking each
against the same free capacity independently would double spend it.

[Allocation](../src/victim.rt) checks the free candidate or selects an
unpinned leaf and claims it before the pool unlinks its old identity.
The host still maintains the free list, radix links, child counts and
row identities. The pairwise argument does not count all readers in a
fleet or prove that an external worker has stopped touching memory.

## One bypass per waiting head

FIFO stays the default. Put `--backfill` first, before the host mode, or
use it alone for the scheduler transcript. With a free batch slot,
[pick](../src/backfill.rt) tries the head including live prefix credit.
Only if that fails can the immediate successor take its place. A failed
attempt spends nothing. One successful bypass spends the head's credit,
even if the successor is cancelled or replaced. Every admitted row still
reserves its full remaining demand. No active row is retracted.

[History.waiting_bound](../proofs/History.antt) sums the admission
contract across a finite history of the same waiting head. The credit
limits later arrivals to one bypass. Their added work is bounded by pool
capacity times page width in token positions. Service already delivered
plus work still ahead cannot exceed the initial work plus that allowance.
The caller must preserve the queue entry, include all prior work and
account for each receipt. Eventual admission also needs finite valid demands,
fair scheduling, terminating transfers and device work, delivery of their
receipts, and eventual release of outstanding pins. The local work bound
gives neither a wall-clock deadline nor unconditional starvation freedom.

The [matched CPU example](../tests/backfill.py) illustrates why this is
opt-in. Three requests arrive together. The middle one needs all four
16-token pages. A round completes one batch, with a 16-token chunk limit.

| First and last request | Middle finishes, FIFO → bypass | Last finishes, FIFO → bypass |
| --- | --- | --- |
| 48 inputs, then 1 | Round 52 → 52 | Round 53 → 1 |
| 1 input, then 48 | Round 5 → 52 | Round 53 → 48 |

Both policies produce the same tokens. A single long successor can
still delay the head by 47 rounds. These counts measure scheduling order.

## A fixed work budget

Use `--backfill-work N` in place of `--backfill` to bound interference by
token positions. A waiting head can let multiple immediate successors
pass. Each successful bypass permanently spends the successor's prompt
length plus its output limit minus one. Reuse and early termination can
reduce actual work. Neither refunds the budget. Failed reservations spend
nothing. The first successor that exceeds the remaining budget blocks
younger work. All modes reserve the entire remaining KV demand.

The same [CPU replay](../tests/backfill.py) compares completion rounds
under each policy with identical outputs and a four-page pool.

| First request and successors | FIFO | One bypass | Budget of 4 |
| --- | --- | --- | --- |
| 48 decode steps, four single-token jobs | Head 52, jobs 53/53/53/53 | Head 52, jobs 1/53/53/53 | Head 52, jobs 1/2/3/4 |
| One step, one 48-step job | Head 5, job 53 | Head 52, job 48 | Head 5, job 53 |
| One step, one four-step job | Head 5, job 9 | Head 8, job 4 | Head 8, job 4 |

The head needs all four pages. These are scheduler rounds with a synthetic
worker. The last case illustrates why FIFO remains the default.

`backfill::metered` checks the debit, head priority, surviving readers
and reservation accounting. `History.metered_bound` bounds the number
of bypasses and total service ahead across a finite history, assuming
the same waiting entry and truthful accounting of all work and receipts.
The executable host supplies those inputs. Eventual admission still needs
the fairness and completion conditions above.

## Learning when to reuse

Append `--adaptive-routing` to a worker's serving arguments. For indexed
routing, give each worker a fresh positive `--route-epoch N` and start
`rattle-dynamo HOSTS HTTP_PORT MODEL ASSETS_DIR INDEX INSTANCE --adaptive-routing`.
This selects `INDEX --adaptive` with the [per-frontend tree](local-index.md).
Use the existing peer modes and domain checks for cross-worker imports.
TP and speculative workers do not accept the timing flag.

* Workers measure submission through accepted receipt, including worker
  and reactor delay. The first observation seeds the rate. Later updates
  weight the old estimate three to one. Cancelled and stale rows do not
  train it. These are service estimates, not kernel timings.
* `/routing/v4` adds five fields after the v3 domain, in microseconds.
  They estimate queue delay, prefill per page, restore per page, extra
  import per page and import setup. The current worker includes setup in
  import time and reports zero separately. A cold profile is all zeros.
  Warm each worker with a prefill. If any eligible worker is cold, the
  entire lookup uses the fixed policy. Malformed profiles are rejected.
* For a warm worker the queue estimate charges one prefill page and one
  decode step per outstanding request. Missing decode, restore and pull
  rates initially cost a full, half and quarter prefill page respectively.
  The router adds uncached prefill work including one final logits page,
  restore work for hits outside GPU memory, and transfer costs for a
  contiguous peer suffix. Local execution wins a tie with a fetch.
  A decision remains a hint. Workers revalidate identity and residency.
* In [lazy split serving](disagg.md) the decode worker can keep a short
  append local. With enough samples the host can veto that choice if
  prefill plus the return transfer and all missing D→P pages cost strictly
  less. Missing rates or a tie preserve the original decision. Existing
  pressure, ownership and transfer fences still apply.

## Reproducing the checks

Use a [checked build](build.md) and run the following CPU cases.

```sh
.venv/bin/python -m tests.survivor "$SGL"
.venv/bin/python -m tests.backfill --binary "$SGL"
.venv/bin/python -m tests.adaptive_route "$ROUTE"
.venv/bin/python -m tests.adaptive_split "$SGL"
.venv/bin/python -m tests.adversarial --binary "$SGL" --fork-matrix
.venv/bin/python -m tests.local_index "$SGL" "$ROUTE" --frontend "$FRONTEND"
```

The tests force full-pool contention, stale receipts, timing reversals
and donor restarts. Their synthetic costs and mock workers test placement
and output consistency. They cannot establish a throughput improvement.
