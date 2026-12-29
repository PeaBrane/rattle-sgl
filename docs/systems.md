# Shared AnTT proofs

[AnTT Systems](https://github.com/PeaBrane/antt-systems) supplies four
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

## Updating the snapshot

[The import script](../tools/systems.sh) pins a commit. It copies Accounting,
Ownership and Progress into the scheduler specs and Fencing into the agent
specs. Rattle gives each binary its own package namespace, so the script
rewrites one import in Progress. The other modules are byte-identical. The
[license](../third_party/antt-systems/LICENSE) accompanies the snapshot.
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
