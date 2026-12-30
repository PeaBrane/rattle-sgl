# Rattle token host

One Rattle executable runs the private token HTTP API and the scheduler.
It admits requests, assigns KV slots, calls `Scheduler::dispatch` directly,
fences cancellation, queues SSE events and retires pages. Model execution
runs in a separate [worker](device.md).

The same host can run aggregate compute, [HiCache and peer pulls](hicache.md),
[two-GPU split serving](disagg.md), [greedy speculation](spec-native.md) or
[TP2](tp_native.md), each with its own worker contract. For text, chat or
OpenEngine gRPC, put the [Rust frontend](native.md) in front of one host
or [route among several](local-index.md). A separate
[agent client](agents.md) can use the frontend's Chat Completions API.

## Run on Linux

Start the [CPU quick start](device.md#cpu-quick-start) pair on an isolated
Linux machine. The commands below use its token port, 9010. To substitute a
local Qwen3-0.6B checkpoint, use the [GPU executor](device.md#qwen3-06b-on-linux).

```sh
curl -N -H 'Content-Type: text/plain' --data '6 65 66 67' http://127.0.0.1:9010/generate/1
curl http://127.0.0.1:9010/metrics
curl -X POST http://127.0.0.1:9010/drain
```

The first decimal word is the output limit (1–128), followed by 1–1,024
token IDs. The usual Qwen layout accepts IDs 0–151,935. TP2 accepts
0–131,071. Use a unique positive u64 request ID. Reusing an accepted ID
returns 409 even after completion. Drain and restart the host and its
workers at the lifetime limit of 1,048,576 accepted IDs.

An accepted turn streams token IDs and a finish reason followed by
`[DONE]` if the socket remains usable. `DELETE /generate/{id}` stops a
live attempt. Closing the socket or its write half also stops it.
`POST /drain` closes admission and exits after outstanding work and
buffered responses retire.

The port handles one bounded request per connection without TLS or
authentication. Keep it on trusted loopback and send input with
`Content-Length`. Use `--kv-events` for [`/cache`](kv-events.md) and
`--route-epoch N` for private [routing snapshots](local-index.md).

`GET /ready` returns 204 while the host accepts new IDs. Drain and
exhaustion of the lifetime ID budget close admission, set readiness to
503 and suppress new routing snapshots. A full queue can still yield 429.
Metrics and opt-in cache snapshots remain available while the host drains.
Readiness cannot detect a lost idle device before a batch is dispatched.

## Decisions and assumptions

- Admission defaults to FIFO. Put an optional [backfill flag](pressure.md)
  before the host mode to let fitting successors pass a blocked head
  within its admission budget. The host caps both active plus waiting
  requests and open generation streams at 128. It uses up to 8 rows
  per batch and 128 tokens per prefill chunk, with 256 pages of 16
  tokens. By default each lane waits for its prior batch to settle.
  [Pipeline mode](device.md#two-batches-in-flight) can submit a second batch
  of independent rows while the first awaits completion. Split and HiCache
  lanes can issue independently when their dependencies permit it.
  The HTTP loop continues servicing sockets during device work.
- An ordinary compute lane can drain up to the scheduler's row limit
  of ready replies per turn. The speculative lane handles one.
  A malformed EOS field or a prediction on a copy acknowledgement
  cannot consume a ticket or extend its deadline.
- A connection holds at most eight ordinary output frames and one reserved
  terminal frame. A full queue stops that request. Partial writes and
  incomplete input have deadlines. Bytes committed before Stop may still
  be delivered. Stop suppresses subsequent output decisions.
- A worker receives a versioned layout and signals readiness after
  initializing and warming its pools. The host allows up to 480 seconds
  for a lane's readiness read before listening and gives an ordinary
  device batch 120 seconds. Rows carry request IDs, tickets, start
  positions, logical page tables and token IDs by value.
- Each [worker reply](device.md#who-owns-a-batch) must attest that all
  physical users of its granted regions have finished. On ambiguous failure,
  restart the host and workers with fresh pools.
  An idle device failure can surface on the next batch after HTTP 200.
  Clients must treat a missing `[DONE]` as an incomplete response.
- The [ordinary row history proof](../notes/scheduler.md#a-request-across-scheduler-turns)
  composes checked dispatch, Stop and completion steps. It bounds service
  in accepted completions and establishes at most one terminal and
  retirement, with no later commits after Stop. The caller must supply
  a coherent row and queue credit, authenticate receipts and apply each
  decision once. The Rust-dialect registry, socket loop, cross-request
  consistency and whole-server progress remain outside the proof. Progress
  requires fair polling, responsive workers and eventual delivery or
  confirmed failure.

## Reproduce

Build the [Linux release executor](device.md#cpu-quick-start) first.
The last command uses one L4 on Modal.

```sh
.venv/bin/python -m unittest tests.test_compute_worker
.venv/bin/python -m tests.reactor --binary "$BINARY"
.venv/bin/python -m tests.peer_interleave --binary "$BINARY"
.venv/bin/python -B -m tests.lane_overlap --binary "$BINARY" --worker "$DEVICE"
SGL_EXECUTOR="$DEVICE" .venv/bin/python -B -m tests.reactor_worker --binary "$BINARY"
modal run tools/validate.py --mode reactor --binary "$BINARY" --executor "$DEVICE" --out results/reactor
```

The [peer histories](../tests/peer_interleave.py) cross cancellation,
receipt order and prefix sharing. The [lane barriers](../tests/lane_overlap.py)
hold a copy while an independent request finishes. They establish
scheduler progress under those schedules. GPU overlap requires a hardware trace.

[`tests.reactor`](../tests/reactor.py) controls ticket delivery and checks
pins across cancellation, stale and crossed replies, two concurrent rows,
cold and warm tokens, disconnect and drain. The remote command runs the
[Rust worker test](../tests/reactor_worker.py) and compares six cold and
warm greedy tokens with eager full-history recomputation in Transformers.

## Combined host regression

`modesCPU6` exercised a matching live ticket with an out-of-range EOS
prediction, an old completion and a crossed ticket. All three left the
requests pending for valid replies. Across the full reactor test, 138
terminal decisions included 131 cancellations. Five invalid replies were
discarded. Pins, commitments and in-flight requests all drained to zero.
See [the scheduler checks](../notes/scheduler.md) for the proof boundary.

## Evidence from the first integrated build

The checked Linux executable had SHA-256
`54b8ef3eef0b392478a2a1c6a398570af713e13beb841ae7704c1e5ffb21ad4a`.
The seven [negative controls](../tools/mutations.sh) each failed their
intended obligation. Restoring the source reproduced both the executable
and its byte-identical verdict.

- The CPU suite exercised 432 bounded fork histories and 256 seeded
  histories on the scheduler. Over HTTP, a held worker reply let the test
  fill 128 slots, observe 429, cancel the issued request, and observe 429
  again before closing the queued clients. The late reply released the
  remaining pins. A retry succeeded. Before the final drain there were
  135 terminal decisions, 130 cancellations, two rejected stale replies,
  zero commitments and zero in-flight rows.
- On one L4, the former Python worker with Qwen3-0.6B at `c1899de289a04d12100db370d81485cdf75e47ca`
  matched all six greedy tokens on both cold and warm requests. The second
  request reused 144 of 150 prompt tokens. Both ended with zero pins and
  zero commitments. This exercised one row at a time. The two-row fault
  test used the CPU fixture.
- An earlier attempt hit a 120-second deadline that included startup.
  The successful run took 168 seconds to signal readiness. The first run
  had no phase measurements. Neither run establishes a serving speedup.
