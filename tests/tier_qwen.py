"""Exercise native HiCache with one CUDA device or the causal checksum worker."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic_ns
from unittest.mock import patch

from serving import tier_device
from tests import pd_qwen, reactor
from tests.reactor_worker import child


WIDTH = tier_device.WIDTH
HELD = {"restore": 6, "spill": 7}
GATE_TIMEOUT = 60


def check_copy_contract(copies):
    """Before admission, exercise the real copy code against every physical K/V plane."""
    import torch

    class Partial(Exception):
        pass

    with torch.inference_mode():
        planes = copies.planes
        width = planes[0][0].numel()
        seed = torch.arange(width, device=planes[0].device).reshape(planes[0][0].shape)
        for index, plane in enumerate(planes):
            plane[0].copy_((seed + index * 17) % 251)
            plane[1].fill_(float("nan"))
        expected = torch.stack([plane[0] for plane in planes]).cpu()
        torch.cuda.synchronize()
        spill = tier_device._Copy(1, 1, 0, 0)
        restore = tier_device._Copy(1, 2, 1, 0)
        copies.execute([spill], False, None)
        assert torch.equal(copies.host[0], expected)

        def interrupted():
            yield planes[0]
            raise Partial

        copies.planes = interrupted()
        try:
            copies.execute([restore], True, None)
        except Partial:
            assert copies.restore.query(), "partial restore returned before its stream drained"
            assert torch.equal(planes[0][1].cpu(), expected[0])
            assert planes[1][1].isnan().all().item()
        else:
            raise AssertionError("missing partial enqueue failure")
        finally:
            copies.planes = planes
        copies.execute([restore], True, None)
        assert torch.equal(torch.stack([plane[1] for plane in planes]).cpu(), expected)
        return dict(planes=len(planes), elements=expected.numel(), partial_drained=True)


def run_device(model, trace, fds):
    with ExitStack() as stack:
        gates = {}
        for lane, fd in zip(HELD, fds, strict=True):
            gates[lane] = stack.enter_context(socket.socket(fileno=int(fd)))
            gates[lane].settimeout(GATE_TIMEOUT)

        class HeldTrace(tier_device._Trace):
            def record(self, lane, rows, started, marks):
                super().record(lane, rows, started, marks)
                if lane in HELD and any(row.rid == HELD[lane] for row in rows):
                    # Outside the trace lock, after stream synchronization, before reply.
                    gates[lane].sendall(b"H")
                    assert gates[lane].recv(1) == b"R", ("missing release", lane)

        class CheckedCopies(tier_device._Copies):
            def __init__(self, pool):
                super().__init__(pool)
                if model != "mock":
                    result = check_copy_contract(self)
                    trace.with_suffix(".copies.json").write_text(json.dumps(result))

        stack.enter_context(patch.object(tier_device, "_Copies", CheckedCopies))
        with trace.open("w", encoding="utf-8") as log, patch.object(tier_device, "_Trace", HeldTrace):
            tier_device.serve(model, log)


@contextmanager
def device_child(model, trace):
    with ExitStack() as stack:
        gates, peers = {}, []
        for lane in HELD:
            gate, peer = socket.socketpair()
            gate.settimeout(GATE_TIMEOUT)
            gates[lane] = stack.enter_context(gate)
            peers.append(stack.enter_context(peer))
        fds = [peer.fileno() for peer in peers]
        worker = subprocess.Popen(
            [sys.executable, "-B", "-m", "tests.tier_qwen", "_device", model, trace, *map(str, fds)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, bufsize=0, pass_fds=fds,
        )
        try:
            for peer in peers:
                peer.close()
            assert select.select([worker.stdout], [], [], reactor.TIMEOUT)[0], "tier worker startup timeout"
            tag, *ports = worker.stdout.readline(128).decode("ascii").split()
            assert tag == "DEVICE" and len(ports) == len(set(ports)) == 3, ports
            yield ports, gates
            assert worker.wait(timeout=10) == 0, worker.returncode
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait(timeout=10)
            worker.stdout.close()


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
            assert gates[lane].recv(1) == b"H", lane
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
            gates[lane].sendall(b"R")
            if lane == "restore":
                report["one_held"] = reactor.wait_metrics(port, active=1, dma=1, inflight=1,
                                                          committed=2, pinned=1)
    report["after_cancel"] = drop(port)
    for key in ("spills", "restores", "cpu_cached"):
        assert report["after_cancel"][key] == before[key], key


def exercise(port, model, gates, report):
    if model != "mock":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)

    def prompt(text, size):
        if model == "mock":
            return list((text.encode() * size)[:size])
        ids = tokenizer.encode(text * size, add_special_tokens=False)
        assert len(ids) >= size
        return ids[:size]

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


def overlap(batches, real):
    stages = {"compute": "forward", "spill": "d2h", "restore": "h2d"}
    clocks = defaultdict(list)
    for line, batch in enumerate(batches, 1):
        lane = batch["lane"]
        start, end = batch["host_start_ns"], batch["host_end_ns"]
        assert lane in stages and start <= end and batch["rows"], batch
        clocks["host"].append((line, lane, start, end))
        marks = batch["cuda"]
        assert len(marks) == int(real), batch
        for mark in marks:
            assert mark["device"] == 0 and mark["stage"] == stages[lane], mark
            start, end = mark["start_ms"], mark["end_ms"]
            assert 0 <= start <= end and isfinite(end), mark
            clocks["cuda:0"].append((line, lane, start, end))

    result = {}
    for clock, spans in clocks.items():
        pairs = {}
        for (i, a, left, right), (j, b, begin, end) in combinations(spans, 2):
            shared = min(end, right) - max(left, begin)
            if a == b or shared <= 0:
                continue
            key = " + ".join(sorted((a, b)))
            pair = pairs.setdefault(key, dict(count=0, max_ms=0))
            pair["count"] += 1
            duration = shared / 1e6 if clock == "host" else shared
            if duration > pair["max_ms"]:
                pair.update(max_ms=duration, trace_lines=[i, j])
        result[clock] = pairs
    return result


def check_trace(batches, report):
    """Reconstruct private compute inputs, checking each CPU read against its full writer prefix."""
    cases = {r["rid"]: r for r in report["requests"]}
    positions = Counter()
    clocks, slots, prefixes = {}, {}, {}
    counts, shapes, gpu = defaultdict(Counter), defaultdict(list), defaultdict(set)
    replay, pending, tickets = [], set(), set()
    for batch in sorted(batches, key=lambda b: b["host_start_ns"]):
        lane, start, end = batch["lane"], batch["host_start_ns"], batch["host_end_ns"]
        if lane == "compute":
            # pd_qwen.replay consumes the original compute batch shape, including mixed rows.
            replay.append(dict(batch, lane="prefill"))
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
            assert 0 <= cpu < tier_device.CPU_PAGES and 0 <= row["gpu"] < tier_device.PAGES, row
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
            # Recompute from this request's own tokens. Preserve the donor's partial
            # prefill and each individual decode that finished an offloaded page.
            for offset, n in prefixes[key]:
                assert offset == pos, (row, offset, pos)
                refill = dict(rid=rid, ticket=ticket, start=offset, count=n)
                replay.append(dict(lane="prefill", host_start_ns=start, rows=[refill]))
                pos += n
            assert pos == positions[rid] + WIDTH
            positions[rid] = pos

    assert not pending and set(clocks) == set(cases), pending
    assert gpu[3, "restore"] <= gpu[2, "spill"] & gpu[1, "spill"]
    expected_restores = {3: 9, 4: 10, 5: 1, 6: 1, 10: 9, 11: 12}
    for rid, r in cases.items():
        r["operations"] = dict(counts[rid])
        r["hit_tokens"] = 0  # No GPU cache hit. All CPU inputs are rebuilt explicitly.
        assert counts[rid]["restore"] == expected_restores.get(rid, 0), r["operations"]
        if r["reason"] == "cancelled":
            assert sum(counts[rid].values()) == (1 if rid == 6 else 2)
            continue
        expected = len(r["prompt"]) + len(r["tokens"]) - (r["reason"] == "length")
        assert positions[rid] == expected, (rid, positions[rid], expected)
    assert counts[9]["spill"] == 1 and counts[3]["spill"] == 0
    assert report["final"]["spills"] == report["final"]["cpu_cached"] == len(slots)
    assert report["final"]["restores"] == sum(expected_restores.values()) - 1
    return replay


def private_replay(model, filename):
    import torch

    batches, requests = json.loads(filename.read_text())
    pd_qwen.replay(model, batches, {r["rid"]: r for r in requests})
    filename.write_text(json.dumps(dict(device=torch.cuda.get_device_name(0), requests=requests)))


def run(binary, model, trace, report):
    reactor.TIMEOUT = 500
    with device_child(model, trace) as (ports, gates):
        with child(binary, "--serve-hicache", "0", *ports, "--kv-events") as host:
            port = reactor.listen_port(host.stdout)
            reactor.TIMEOUT = 150
            exercise(port, model, gates, report)
            assert reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}

    if model != "mock":
        report["copy_probe"] = json.loads(trace.with_suffix(".copies.json").read_text())
    batches = [json.loads(line) for line in trace.read_text().splitlines()]
    report["batch_counts"] = Counter(b["lane"] for b in batches)
    intervals = report["interval_overlap"] = overlap(batches, model != "mock")
    report["cuda_compute_dma_overlap"] = None if model == "mock" else any(
        "compute" in pair for pair in intervals["cuda:0"]
    )
    report["timing_scope"] = (
        "Same-device CUDA event spans can include launch gaps. Held ACKs delay publication "
        "after synchronization. Peer progress during that delay does not establish hardware "
        "overlap. Concurrent kernel or DMA activity and speedup require separate measurements."
    )
    plan = check_trace(batches, report)
    if model == "mock":
        report["oracle"] = "full-history checksum"
        for r in report["requests"]:
            count = 0 if r["reason"] == "cancelled" else r["limit"]
            r["reference"] = reactor.expected_tokens(r["prompt"], count)
    else:
        # Isolate the second Qwen instance and keep the watchdog outside CUDA calls.
        report["oracle"] = "same Qwen implementation, private KV, observed inputs and compute shapes"
        with TemporaryDirectory(dir=trace.parent) as temp:
            data = Path(temp) / "replay.json"
            data.write_text(json.dumps([plan, report["requests"]]))
            subprocess.run([sys.executable, "-B", "-m", "tests.tier_qwen", "_replay", model, data],
                           stdin=subprocess.DEVNULL, check=True)
            report.update(json.loads(data.read_text()))
    cases = {r["rid"]: r for r in report["requests"]}
    report["mismatch_ids"] = [
        rid for rid, r in cases.items() if r["reference"] != r["tokens"] or r.get("mismatches")
    ]
    assert not report["mismatch_ids"], report["mismatch_ids"]
    assert cases[1]["tokens"] == cases[3]["tokens"], "cold and restored outputs diverged"
    assert len(cases[5]["tokens"]) >= 8, "fork produced fewer than eight tokens"
    report["passed"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", required=True, help="mock or local Qwen3-0.6B directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline", type=float, default=510, help="wall deadline in seconds")
    args = parser.parse_args()
    if not isfinite(args.deadline) or args.deadline <= 0:
        parser.error("--deadline must be a finite positive number of seconds")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    trace = args.out.with_suffix(".trace.jsonl")
    report = dict(model="mock" if args.model == "mock" else "Qwen3-0.6B", trace=trace.name,
                  deadline_seconds=args.deadline, passed=False, requests=[])

    def expire(_signum, _frame):
        raise TimeoutError(f"HiCache test exceeded its {args.deadline:g}s deadline")

    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, args.deadline)
        run(args.binary.resolve(), args.model, trace, report)
    except BaseException as exc:
        report["passed"] = False
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "requests"}), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_device"]:
        run_device(sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
    elif sys.argv[1:2] == ["_replay"]:
        private_replay(sys.argv[2], Path(sys.argv[3]))
    else:
        main()
