"""Trace HiCache with the causal checksum worker.

For a GPU run tests.native_modes with --binary BINARY --worker EXECUTOR
--model MODEL --out native-modes.json. See docs/device.md.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import json
from time import monotonic_ns

from tests import pd_qwen, reactor
from tests.lane_proxy import CPU_PAGES, PAGES, TIER_LANES, WIDTH, Hold, overlap, traced
from tests.reactor_worker import child


HELD = {"restore": 6, "spill": 7}


@contextmanager
def device_child(trace):
    gates = {name: Hold() for name in HELD}

    def hold(lane, rows, reply):
        if any(row.rid == HELD.get(lane.name) for row in rows):
            gates[lane.name].pause()

    with traced("tier", trace, hold) as ports:
        try:
            yield ports, gates
        finally:
            for gate in gates.values():
                gate.release.set()


def drop(port):
    idle = reactor.wait_metrics(port, **reactor.IDLE, dma=0)
    assert reactor.request_json(port, "POST", "/drop_gpu") == {"dropped": True}
    assert reactor.request_json(port, "GET", "/cache") == []
    return idle


def cancel_pair(port, base, retry, peer, gates, report):
    before = report["before_cancel"]
    records = report["requests"]
    held = []
    with ExitStack() as stack:
        for lane, rid in HELD.items():
            prompt = base if lane == "restore" else retry
            stream = stack.enter_context(reactor.generate(port, rid, prompt, 8))
            gates[lane].wait()
            record = dict(rid=rid, case="cancel_" + lane, prompt=prompt, limit=8,
                          tokens=[], reason="cancelled", held_ns=monotonic_ns())
            records.append(record)
            held.append((stream, record))
        debt = sum((len(r["prompt"]) + r["limit"] - 2) // WIDTH + 1 for _, r in held)
        for stream, record in held:
            rid = record["rid"]
            record["delete_ns"] = monotonic_ns()
            assert reactor.request_json(port, "DELETE", f"/generate/{rid}") == {"cancelled": True}
            reactor.finish(stream, rid, "cancelled")
            record["cancelled_ns"] = monotonic_ns()
            reactor.request_json(port, "DELETE", f"/generate/{rid}", status=404)
        reactor.request_json(port, "POST", "/drop_gpu", status=409)
        expected = dict(active=2, waiting=0, pinned=2, dma=2, inflight=2, committed=debt,
                        cpu_cached=before["cpu_cached"], cancelled=2)
        report["held"] = reactor.wait_metrics(port, **expected, terminals=7)
        records.append(pd_qwen.stream(port, 8, "peer", peer, 8))
        report["peer_finished"] = reactor.wait_metrics(port, **expected, terminals=8)
        assert reactor.request_json(port, "GET", "/cache") == []
        for lane, (_, record) in zip(HELD, held, strict=True):
            record["release_ns"] = monotonic_ns()
            gates[lane].release.set()
            if lane == "restore":
                report["one_held"] = reactor.wait_metrics(port, active=1, dma=1, inflight=1,
                                                          committed=2, pinned=1)
    report["after_cancel"] = drop(port)
    for key in ("spills", "restores", "cpu_cached"):
        assert report["after_cancel"][key] == before[key], key


def exercise(port, gates, report):
    prompt = pd_qwen.prompt
    cases = report["requests"]
    base = prompt(" red blue green", 157)
    distinct = prompt(" gold silver copper", 193)
    retry = prompt(" spring summer autumn winter", WIDTH)
    fork = base.copy()
    fork[WIDTH] = distinct[1]
    assert fork[WIDTH] != base[WIDTH] and fork[2 * WIDTH:] == base[2 * WIDTH:]
    cold = pd_qwen.stream(port, 1, "cold", base, 12)
    cases.append(cold)
    assert len(cold["tokens"]) == 12, cold
    history = base + cold["tokens"]
    edges = reactor.request_json(port, "GET", "/cache")
    assert edges == [[i, history[i * WIDTH:(i + 1) * WIDTH]] for i in range(10)], edges
    report["cold"] = drop(port)
    assert report["cold"]["spills"] == 10

    # Clobber the former GPU slots so a missing restore cannot pass on old bytes.
    cases.append(pd_qwen.stream(port, 2, "overwrite", distinct, 8))
    drop(port)
    cases.append(pd_qwen.stream(port, 3, "restored", base, 12))
    report["restored"] = drop(port)
    cases.append(pd_qwen.stream(port, 4, "append", history, 8))
    drop(port)
    cases.append(pd_qwen.stream(port, 5, "fork", fork, 12))
    report["before_cancel"] = drop(port)
    cancel_pair(port, base, retry, prompt(" north south east west", 5), gates, report)
    cases.append(pd_qwen.stream(port, 9, "recovery", retry, 8))
    drop(port)

    # Only independent prefixes in the wave. No gate delays affect these intervals.
    wave = [
        (10, "reload_a", base, 12), (11, "reload_b", distinct, 8),
        (12, "fresh_a", prompt(" apple pear plum", 317), 12),
        (13, "fresh_b", prompt(" cat dog horse", 349), 12),
    ]
    pool = ThreadPoolExecutor(max_workers=len(wave))
    try:
        jobs = [pool.submit(pd_qwen.stream, port, *args) for args in wave]
        cases.extend(job.result() for job in jobs)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    report["final"] = reactor.wait_metrics(port, **reactor.IDLE, dma=0, hits=0,
                                            terminals=len(cases), cancelled=2, stale=0)


def check_trace(batches, report):
    """Check each CPU read against its full writer prefix and page boundaries."""
    cases = {r["rid"]: r for r in report["requests"]}
    positions = Counter()
    clocks, slots, prefixes = {}, {}, {}
    counts, shapes, gpu = defaultdict(Counter), defaultdict(list), defaultdict(set)
    pending, tickets = set(), set()
    for batch in sorted(batches, key=lambda b: b["host_start_ns"]):
        lane, start, end = batch["lane"], batch["host_start_ns"], batch["host_end_ns"]
        for row in batch["rows"]:
            rid, ticket = row["rid"], row["ticket"]
            r = cases[rid]
            assert ticket > 0 and ticket not in tickets, row
            tickets.add(ticket)
            last, previous = clocks.get(rid, (0, 0))
            assert last <= start and previous < ticket, row
            clocks[rid] = (end, ticket)
            counts[rid][lane] += 1
            assert (rid in pending) == (lane == "spill"), row
            pos = positions[rid]
            length = len(r["prompt"])
            cancelled = r["reason"] == "cancelled"
            if rid == 8:
                for held in HELD.values():
                    assert cases[held]["cancelled_ns"] <= start <= end <= cases[held]["release_ns"]
            if lane == "compute":
                n = min(WIDTH - pos % WIDTH, length - pos) if pos < length else 1
                assert (row["start"], row["count"]) == (pos, n), row
                shapes[rid, pos // WIDTH].append((pos, n))
                pos += n
                positions[rid] = pos
                if pos % WIDTH == 0 and tuple((r["prompt"] + r["tokens"])[:pos]) not in prefixes:
                    pending.add(rid)
                continue

            cpu = row["cpu"]
            assert 0 <= cpu < CPU_PAGES and 0 <= row["gpu"] < PAGES, row
            gpu[rid, lane].add(row["gpu"])
            if cancelled:
                assert HELD[lane] == rid
                assert end <= r["held_ns"] <= r["delete_ns"] <= r["cancelled_ns"] <= r["release_ns"]
            if lane == "spill":
                pending.remove(rid)
                key = tuple((r["prompt"] + r["tokens"])[:pos])
                assert len(key) == pos and cpu not in slots and key not in prefixes, row
                if not cancelled:
                    slots[cpu] = key
                    prefixes[key] = shapes[rid, pos // WIDTH - 1]
                continue

            assert lane == "restore" and pos % WIDTH == 0 and pos + WIDTH < length, row
            key = tuple(r["prompt"][:pos + WIDTH])
            assert slots[cpu] == key, row
            if cancelled:
                continue
            # Verify the donor's partial prefill and individual decode spans cover the page.
            for offset, n in prefixes[key]:
                assert offset == pos, (row, offset, pos)
                pos += n
            assert pos == positions[rid] + WIDTH
            positions[rid] = pos

    assert not pending and set(clocks) == set(cases), pending
    assert gpu[3, "restore"] <= gpu[2, "spill"] & gpu[1, "spill"]
    expected_restores = {3: 9, 4: 10, 5: 1, 6: 1, 10: 9, 11: 12}
    for rid, r in cases.items():
        r["operations"] = dict(counts[rid])
        r["hit_tokens"] = 0
        assert counts[rid]["restore"] == expected_restores.get(rid, 0), r["operations"]
        if r["reason"] == "cancelled":
            assert sum(counts[rid].values()) == (1 if rid == 6 else 2)
            continue
        expected = len(r["prompt"]) + len(r["tokens"]) - (r["reason"] == "length")
        assert positions[rid] == expected, (rid, positions[rid], expected)
    assert counts[9]["spill"] == 1 and counts[3]["spill"] == 0
    assert report["final"]["spills"] == report["final"]["cpu_cached"] == len(slots)
    assert report["final"]["restores"] == sum(expected_restores.values()) - 1


def run(binary, trace, report):
    reactor.TIMEOUT = 500
    with device_child(trace) as (ports, gates):
        with child(binary, "--serve-hicache", "0", *ports, "--kv-events") as host:
            port = reactor.listen_port(host.stdout)
            reactor.TIMEOUT = 150
            exercise(port, gates, report)
            assert reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}

    batches = [json.loads(line) for line in trace.read_text().splitlines()]
    report["batch_counts"] = Counter(b["lane"] for b in batches)
    report["interval_overlap"] = overlap(batches, TIER_LANES)
    report["timing_scope"] = "Loopback executor round trips before deliberate reply delays."
    report["cuda_compute_dma_overlap"] = None
    check_trace(batches, report)
    report["oracle"] = "full-history checksum"
    for r in report["requests"]:
        count = 0 if r["reason"] == "cancelled" else r["limit"]
        r["reference"] = reactor.expected_tokens(r["prompt"], count)
    cases = {r["rid"]: r for r in report["requests"]}
    report["mismatch_ids"] = [
        rid for rid, r in cases.items() if r["reference"] != r["tokens"]
    ]
    assert not report["mismatch_ids"], report["mismatch_ids"]
    assert cases[1]["tokens"] == cases[3]["tokens"], "cold and restored outputs diverged"
    assert len(cases[5]["tokens"]) >= 8, "fork produced fewer than eight tokens"
    report["passed"] = True


if __name__ == "__main__":
    pd_qwen.run_cli(__doc__, "HiCache", run)
