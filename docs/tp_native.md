# Native two-rank control

`sgl --serve-tp2 PORT LEADER_PORT FOLLOWER_PORT [--kv-events]` serves the
same local token HTTP API as `--serve`. Both single-use rank listeners must
exist before startup. Rank 0 is the fixed leader. The host owns the leader's
decision state and both launch grants. The model workers never own request
tickets or send HTTP output. This mode uses one TP2 group per scheduler.
The TP2 worker does not support disaggregation or HiCache.

## What the controller checks

The host calls the same [Rattle protocol](../protocols/ranks/src/protocol.rt)
as the [standalone rank controller](../protocols/ranks/README.md). Both the
source and the [specifications](../specs/Ranks.antt) are linked into the
scheduler source tree. One proposal installs a consecutive batch sequence,
the first row's unique ticket and the agreed number of collectives. The host
sends the identical descriptor to both workers, including request IDs, ticket
numbers, offsets, page tables and input tokens. Workers compare the descriptor
and exact ordered script with each other before READY. The controller checks
their announced counts. The ticket tag alone cannot prove script agreement.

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

The separate GPU test needs the two-GPU environment used by
[the synthetic rank test](../tests/ranks.py). It starts a native host and
two local rank listeners. Gloo compares descriptors and operands, NCCL runs
five BF16 all-reduces and a vocabulary gather on each committed batch. The
fixture issues three cold Stops, before the first permit and after enqueue
of the second reduction and final gather. It checks synchronized state
against the reference, logits, launches,
streamed tokens, a 128-token prefix fork, decode and final drain. Per-rank
reports land in the selected output directory. This is a shortened seeded
Nemotron-H architecture exercise. It covers neither real weights nor general
hybrid checkpoint retention. In particular the fork is chosen at a stored
128-token checkpoint.

```sh
.venv/bin/python -B -m torch.distributed.run --standalone --nproc-per-node=2 \
    --module tests.tp_nccl --binary "$BINARY" --output results
```

`modesTP6` recorded 38 NCCL launches on each L4. Both ranks released
three aborted and five committed plans in the same order. The first
three requests published no cache entries. The fifth reused 128 tokens.
All five requests ended with zero pins and commitments. The CPU run
`modesCPU6` rejected 25 invalid or stale rank packets, including identical
invalid predictions sent by both ranks. This is a correctness check.
The MoE kernels used default tuning on these devices.
