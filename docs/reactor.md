# Integrated token server

The host runs the HTTP/1.1 event loop and scheduler in one Rattle executable.
It admits requests, assigns KV slots, calls `Scheduler::dispatch` directly,
fences cancellation, queues SSE events and retires pages.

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
token IDs in the worker's vocabulary with an upper bound of 151,935.
Use a unique positive u64 request ID. A duplicate receives 409 even after
completion. Restart the pair after draining at the lifetime cap of
1,048,576 IDs. Each accepted turn
streams token IDs and one finish reason followed by `[DONE]`. A broken
connection can prevent delivery. `DELETE /generate/{id}` stops a live
attempt. A client write half-close also means Stop. Drain rejects new
generation, allows pending cancellation and exits when outstanding work
and buffered responses retire.

The port handles one bounded request per connection without TLS or
authentication. Keep it on trusted loopback and send input with
`Content-Length`. Use the [Rust frontend](native.md)
for text or OpenEngine gRPC. Optional host flags enable private
[`/cache`](kv-events.md) and [`/routing`](local-index.md) views.

`GET /ready` returns 204 while the host accepts new IDs. Drain and
exhaustion of the lifetime ID budget close admission, set readiness to
503 and suppress new routing snapshots. A full queue can still yield 429.
Metrics and opt-in cache snapshots remain available while the host drains.
Readiness cannot detect a lost idle device before a batch is dispatched.

## Decisions and assumptions

- Admission defaults to FIFO. Put [`--backfill`](pressure.md) before the
  mode to let one fitting successor pass a blocked head once.
  The host has room for 128 requests, 8 rows per batch, 128
  tokens per chunk and 256 pages of 16 tokens. A new batch waits for
  every ticket of the prior batch on that lane. The [split host](disagg.md)
  can issue other lanes independently. Other sockets continue to make progress
  during device work. A stalled device can still block all generation.
- An ordinary compute lane can drain up to the scheduler's row limit
  of ready replies per turn. The speculative lane handles one.
  A malformed EOS field or a prediction on a copy acknowledgement
  cannot consume a ticket or extend its deadline.
- A connection holds at most eight ordinary output frames and one reserved
  terminal frame. A full queue stops that request. Partial writes and
  incomplete input have deadlines. Bytes committed before Stop may still
  be delivered. Stop suppresses subsequent output decisions.
- A worker receives a versioned layout, initializes its own tensors and
  signals readiness after warmup. The host allows 480 seconds for readiness
  before listening and 120 seconds for each batch. It uses a fresh pool and never reconnects across
  a worker failure. Rows carry owned copies of request IDs, tickets, start
  positions, logical page tables and token IDs. No borrowed buffers or
  device pointers cross the socket. No pages move between worker incarnations.
- Each [worker reply](device.md#who-owns-a-batch) must attest that all
  physical users of its granted regions have finished. On ambiguous failure,
  the host stops and the operator retires that worker and its storage.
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

```sh
.venv/bin/python -m unittest tests.test_compute_worker
.venv/bin/python -m tests.reactor --binary "$BINARY"
.venv/bin/python -m tests.peer_interleave --binary "$BINARY"
.venv/bin/python -m tests.lane_overlap --binary "$BINARY"
.venv/bin/python -m tests.reactor_worker --binary "$BINARY"
modal run tools/validate.py --mode reactor --binary "$BINARY" --out results/reactor
```

The [peer histories](../tests/peer_interleave.py) cross cancellation,
receipt order and prefix sharing. The [lane barriers](../tests/lane_overlap.py)
hold a copy while an independent request finishes. They establish
scheduler progress under those schedules. GPU overlap requires a hardware trace.

[`tests.reactor`](../tests/reactor.py) controls ticket delivery and checks
pins across cancellation, stale and crossed replies, two concurrent rows,
cold and warm tokens, disconnect and drain. The remote command runs the
[reference GPU worker](../tests/reactor_worker.py) and compares six cold and
warm greedy tokens with eager full-history recomputation.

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
- On one L4, Qwen3-0.6B at `c1899de289a04d12100db370d81485cdf75e47ca`
  matched all six greedy tokens on both cold and warm requests. The second
  request reused 144 of 150 prompt tokens. Both ended with zero pins and
  zero commitments. This exercised one row at a time. The two-row fault
  test used the CPU fixture.
- An earlier attempt hit a 120-second deadline that included startup.
  The successful run took 168 seconds to signal readiness. The first run
  had no phase measurements. Neither run establishes a serving speedup.
