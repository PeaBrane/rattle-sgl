# Tensor-parallel serving with two ranks

`"$BINARY" --serve-tp2 PORT LEADER_PORT FOLLOWER_PORT [--kv-events]`
serves the [private token API](reactor.md) with one fixed TP2 group.
Start both rank listeners before the host. The host owns launch permits,
request tickets and HTTP publication. Rank 0 is the fixed leader.

Use the [CPU or two-GPU test harness](#tests) to launch compatible rank
listeners. The tested GPU path is a synthetic Nemotron-H fixture with
NCCL and two ranks. It has a 131,072-entry token layout. Real checkpoints,
larger groups, disaggregation and HiCache are outside this mode's coverage.

## What the controller checks

The host calls the same [Rattle protocol](../protocols/ranks/src/protocol.rt)
as the [standalone rank controller](../protocols/ranks/README.md). Both the
source and the [specifications](../specs/Ranks.antt) are linked into the
scheduler source tree. One proposal installs a consecutive batch sequence,
the first row's unique ticket and the agreed number of collectives. The host
sends the identical descriptor to both workers, including request IDs, ticket
numbers, offsets, page tables and input tokens. Both workers must agree on
the descriptor and exact ordered script before READY. The controller checks
the announced counts. The GPU fixture compares the descriptors and scripts
over Gloo.

A permit authorizes the local computation leading up to exactly one scripted
collective, including the final sampling step on the last ordinal. The next
permit requires both ranks to have synchronized the preceding ordinal. The
[receipt and retirement contracts](../src/rank_gate.rt) bind controls to
the connected rank and sequence, require a positive synchronization report for
DONE and RELEASE, and consume a saved ticket at most once after both releases.
On commit both predictions for every row must agree before the first row
reaches the scheduler's completion and streaming policy.

An individual Stop decides its terminal immediately and suppresses token
and KV publication for that row. Peers in the batch continue. Once all rows
are stopped, the host aborts before the first permit or drains the current
ordinal and then aborts. A Stop after the group commit decision still suppresses
the affected row while releases are outstanding. No Stop frees a live ticket.
Every path waits for both releases before retirement and the next proposal.

The functional contracts cover the Rattle transitions. Rust-dialect event
ordering, descriptor storage, row matching, comparison of predictions and
wiring to the scheduler need integration tests. Neither the socket identity
nor the truth of worker reports follows from the proofs. Workers must execute
the announced operations on the correct allocations, finish all device and
transfer accesses before acknowledging quiescence, and honor each permit once.
Progress needs healthy workers, delivery, fair servicing, matching collective
participation and terminating compute. Timeouts, disconnects and disagreement
terminate the instance without authorizing reuse. Discard the whole group and
pool. There is no reconnect, rank replacement or recovery within an instance.

## Private loopback wire

All integers are little endian. Rank r receives the usual four u32 startup
words, with magic 0x54503200 + r. Reply with RDY3 and a shared fresh 16-byte
incarnation. Its low 64 bits are a nonzero epoch. Both sockets belong to
that group until shutdown.

| Host message | Fields after the sequence (u64) |
| --- | --- |
| Prepare | Op 0 (u32), count (u32), standard compute rows |
| Permit | Op 2 (u32), zero-based collective index (u32) |
| Finish | Op 5 (u32), decision 1 for commit or 2 for abort (u32) |

Each worker packet contains sequence, request ID and value (three u64),
then code and flags (two u32). The flags are twice the rank plus one bit.
For a control packet the request ID is zero, and the bit attests quiescence.
READY has code 1 and a positive u32 collective count. DONE has code 3
and the permitted index. RELEASE has code 6 and the applied decision.
For a nonzero request ID the value is the row ticket, the code is a token,
and the bit indicates EOS. After a commit each worker supplies all row
predictions before its final RELEASE. An abort has no predictions.
This wire version fixes the vocabulary at 131,072 entries. The host rejects
out-of-range prompts before admission and rejects each invalid prediction
even when both ranks agree or set EOS.

## Tests

After the [checked Linux build](build.md) run the deterministic CPU test.
It holds rank receipts through cancellation and injects stale sequences,
swapped rank IDs, non-quiescent reports, wrong ordinals, crossed tickets,
duplicates, mixed incarnations and inconsistent results.

```sh
.venv/bin/python -B -m tests.tp_reactor --binary "$BINARY"
```

The [GPU test](../tests/tp_nccl.py) starts the same host with two rank
listeners on one machine. Use the CUDA dependencies of the
[synthetic rank test](../tests/ranks.py). Each committed batch executes
five BF16 all-reduces and a vocabulary gather over NCCL. The fixture
issues three cold Stops before the first permit, after enqueue of the
second reduction, and after enqueue of the final gather. It checks
synchronized state, logits and streamed tokens against the reference,
as well as launches, decode, reuse at a deliberately retained
128-token checkpoint and drain. Each rank writes a separate report.

```sh
.venv/bin/python -B -m torch.distributed.run --standalone --nproc-per-node=2 \
    --module tests.tp_nccl --binary "$BINARY" --output results
```

In the recorded two-L4 run `modesTP6`, each rank launched 38 NCCL
collectives. Both ranks released three aborted and five committed plans
in the same order. The first
three requests published no cache entries. The fifth reused 128 tokens.
All five requests ended with zero pins and commitments. The CPU run
`modesCPU6` rejected 25 invalid or stale rank packets, including identical
invalid predictions sent by both ranks. This is a correctness check.
The MoE kernels used default tuning on these devices.
