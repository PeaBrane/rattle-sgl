# Shared AnTT proofs

[AnTT Systems](https://github.com/PeaBrane/antt-systems) supplies six
small, runtime-independent modules. Rattle checks them together with the
application proofs. They add no runtime calls or dependencies.

## Where the proofs apply

* **KV capacity.** [The scheduler specs](../specs/Lib.antt) count physical
  occupancy with a weight of one for a nonzero refcount. In
  [Shared](../proofs/Shared.antt), `occupancy_write` uses `sumBy-set` to
  account for both the original and replacement value at the actual index.
* **Concurrent readers.** A sparse write updates the visited part of a page
  table and preserves all other slots. `after_grant` and `after_release`
  use the same preservation proof. Releasing a shared slot requires evidence
  of at least two readers before the decrement. The caller still has to bind
  the rows to the right requests and establish the shared-reader invariant.
* **Row retirement.** [Reclamation](../specs/Reclamation.antt) converts the
  checked writes in [`release_table`](../src/pages.rt) into exact counts.
  On success the total number of references drops by the row length.
  Occupancy drops by the number of entries whose **old** count was one.
  With a complete inventory of owners, the new counts match precisely the
  remaining rows. Each is still releasable, including identical rows,
  without a separate `copinned` assumption for each pair. The caller must
  supply that inventory and identify the owner being removed. The count
  equalities also hold when the caller has no inventory.
* **Queue pressure.** [History](../proofs/History.antt) proves the spending
  limits separately for one bypass and for metered backfill. Both use
  `work_bound` to add up service over the trace. Idle turns consume no
  service, so an infinite wait is consistent with this finite bound. See the
  [progress assumptions](pressure.md).
* **Agent publication.** Each [turn step](../protocols/agent/src/turn.rt)
  proves two projections of its old state, new state, event epoch and result.
  One covers all stream grants. The second seals reasoning as soon as text
  starts or reasoning ends. A granted Stop or steer closes both for this
  epoch. [The history proof](../protocols/agent/specs/Publication.antt)
  rules out a later grant on the sealed channel carrying this or an older
  epoch, even after a restart. The host must present consecutive events from
  one turn, preserve their tags and obey the grants. Bytes already sent and
  physical GPU retirement are outside this guarantee.

## Closing a shared row

Suppose the closing row is `[0, 2]`, the other rows are `[0, 1]` and
`[0]`, and the counts are `[3, 1, 1, 0]`. [The proof](../proofs/Shared.antt)
applies `account` to the validated release. The counts become `[2, 1, 0, 0]`,
removing two references and unpinning just page 2. Applying `retire` and
`reader` to the inventory proves that each remaining row still has its pins.

[`ledger::close`](../src/ledger.rt) carries these guarantees through when
the row is recycled. For demand 3, the two-page row also gives back one
reserved slot, reducing the commitment by two. A deferred Stop leaves both
counters unchanged. A page with zero readers may still have a published
cache key, so unpinning does not imply an immediate free-list insertion.

## Overlapping reservation attempts

[`admit::reserve`](../src/admit.rt) proves that its exact return value equals
[`quote`](../specs/Lib.antt). The function checks remaining capacity by
subtraction. The spec checks that shared credit fits both the request and
the current commitment, then compares commitment plus demand with capacity
plus credit using mathematical integers.

[The admission proof](../proofs/Admission.antt) uses this return guarantee
on each stream's snapshot. A stream may reread the commitment before its
decision. It must atomically validate that the snapshot still matches and
apply the result, even for a refusal. On every finite trace that starts
within capacity and matches each invocation, decision and reply on its
stream, [Refinement](../specs/Refinement.antt) gives a serial history in
commit order. The final commitment is within capacity, the replies agree
with that history and nonoverlapping calls keep their order.

In the checked example, both streams read 3 committed pages out of 8.
Stream 1 needs 4 pages with 1 shared and commits `Some(6)`. Stream 0 needs
6 with 2 shared. Its original `Some(7)` would overwrite stream 1's charge,
so it must retry. It now receives `None` and replies before stream 1.
The proof covers this abstract protocol. It assumes authenticated credit
and atomic validation, and does not establish host synchronization or
eventual completion.

## Updating the snapshot

[The import script](../tools/systems.sh) pins a commit. It copies Accounting,
Ownership, Reclamation, Refinement and Progress into the scheduler specs
and Fencing into the agent specs. Rattle gives each binary its own package
namespace, so the script rewrites the Systems imports in Progress,
Reclamation and Refinement.
The other modules are byte-identical. The snapshot includes the
[license](../third_party/antt-systems/LICENSE).
Ordinary proof builds use the files in this checkout. CI compares them to
the pinned upstream blobs.

To update, first check the library, then change `revision` in the script.
Supply a local clone containing that commit to work offline, or omit the
clone path to fetch that revision into a temporary directory.

```sh
tools/systems.sh --write ../antt-systems
tools/systems.sh --check ../antt-systems
git diff -- specs protocols/agent/specs third_party/antt-systems
```

Review the imported changes and run the [checked build](build.md)
for both the scheduler and agent before merging a new pin.
