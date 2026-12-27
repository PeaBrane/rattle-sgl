# Integrated token server

The experimental host runs an HTTP/1.1 event loop and the existing scheduler
in one Rattle executable. It admits a request, assigns KV slots, issues
chunks, fences cancellation, queues SSE events and retires pages. It calls
`Scheduler::dispatch` directly. Only the device batch crosses a worker link.
There is no per-step Python scheduler client on this path.

## Run on Linux

Use the [checked build](build.md) from this revision. Start a private
loopback worker in one terminal and pass its printed port in another.
The mock is a causal checksum. A local BF16 Qwen3-0.6B directory selects
the [CUDA implementation](device.md) in a GPU-enabled build.
Use a trusted isolated host. Neither socket authenticates peers.

```sh
cargo build --locked --release --manifest-path native/executor/Cargo.toml
native/executor/target/release/sgl-executor --model mock --port 9011
```

```sh
"$BINARY" --serve 9010 9011
```

```sh
curl -N -H 'Content-Type: text/plain' --data '6 65 66 67' http://127.0.0.1:9010/generate/1
curl http://127.0.0.1:9010/metrics
curl -X POST http://127.0.0.1:9010/drain
```

The first decimal word is the output limit (1–128), followed by 1–1,024
token IDs in the Qwen embedding range. Use a unique positive u64 request
ID. A duplicate receives 409 even after completion. Restart the pair
after draining at the lifetime cap of 1,048,576 IDs. Each accepted turn
streams token IDs and one finish reason followed by `[DONE]`. A broken
connection can prevent delivery. `DELETE /generate/{id}` stops a live
attempt. A client write half-close also means Stop. Drain rejects new
generation, allows pending cancellation and exits when outstanding work
and buffered responses retire.

The port handles one bounded request per connection and supports neither
TLS nor chunked input. Use the [Rust frontend](native.md) for text or
OpenEngine gRPC. For the [native Dynamo worker](dynamo.md), pass
`--kv-events` after the two ports. This opts the host into a private
`GET /cache` route containing raw token IDs. It returns 404 by default.
The [ZeroGPU chat](../demo/README.md) uses a separate adapter.

`GET /ready` returns 204 while the host accepts new IDs. Drain and
exhaustion of the lifetime ID budget close admission, set readiness to
503 and suppress new routing snapshots. A full queue can still yield 429.
Metrics and opt-in cache snapshots remain available while the host drains.
Readiness cannot detect a lost idle device before a batch is dispatched.

## Decisions and assumptions

- Admission is FIFO with room for 128 requests, 8 rows per batch, 128
  tokens per chunk and 256 pages of 16 tokens. A new batch waits for
  every ticket of the prior batch on that lane. The [split host](disagg.md)
  can issue other lanes independently. Other sockets continue to make progress
  during device work. A stalled device can still block all generation.
- An ordinary compute lane can drain up to the scheduler's row limit
  of ready replies per turn. The speculative lane still handles one.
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
- The worker must honor read and write regions and finish every user of
  those regions before reporting the ticket. The CUDA adapter synchronizes
  before replies. On an ambiguous failure, the host stops the instance.
  A timeout never certifies the old pages for reuse. Operators must retire
  that worker and use fresh storage. There is no recovery of in-flight work.
  The host polls the link only during a batch. A worker lost while idle
  can therefore cause a new stream to end after HTTP 200 without `[DONE]`.
  Clients must treat a missing end marker as an incomplete response.
- The total Rattle helpers check ticket resolution, cancellation, terminal
  decisions and publication under a supplied queue credit. The Rust dialect
  within the executable still owns socket I/O, registry consistency,
  exactly-once consumption of a decision and applying it to the page table.
  These are tested obligations. The complete cross-request invariant and
  eventual termination of the server have no end-to-end proof. Progress
  requires fair polling, a responsive worker and eventual delivery or
  confirmed failure. See [scheduler contracts](../notes/scheduler.md).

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

The first loopback test controls actual ticket delivery and observes pool
counters before acknowledging an in-flight cancellation. It injects stale
and crossed replies, exercises two concurrent rows, compares cold and warm
tokens, closes a stream and drains at EOS. The second uses the real worker
protocol. The GPU command compares six greedy tokens before and after prefix
reuse with eager full-history recomputation. This is a correctness workload.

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
