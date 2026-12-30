"""Trace eager PD with checksum pools.

For two GPUs build sgl-executor with --features nixl, then run
sgl-executor --mode pd --model MODEL and follow docs/disagg.md.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from math import isfinite
from pathlib import Path
import signal
from threading import Event
from time import monotonic_ns

from tests import reactor
from tests.wire import EOS
from tests.lane_proxy import Hold, PD_LANES, WIDTH, overlap, traced
from tests.reactor_worker import child

CHUNK = 128
CANCEL_RID = 10


@contextmanager
def device_child(trace):
    gate = Hold()

    def hold(lane, rows, reply):
        if lane.name == "decode" and any(row.rid == CANCEL_RID for row in rows):
            gate.pause()

    with traced("pd", trace, hold) as ports:
        try:
            yield ports, gate
        finally:
            gate.release.set()


def cancel_held_decode(port, response, gate, record):
    gate.wait()
    rid = record["rid"]
    record["delete_ns"] = monotonic_ns()
    ack = reactor.request_json(port, "DELETE", f"/generate/{rid}")
    record["ack_ns"] = monotonic_ns()
    assert ack == {"cancelled": True}, ack
    reactor.finish(response, rid, "cancelled")
    length = len(record["prompt"])
    issued = length + len(record["tokens"])
    demand = length + record["limit"] - 1
    expected = dict(active=1, waiting=0, pinned=(issued + WIDTH - 1) // WIDTH,
                    committed=(demand + WIDTH - 1) // WIDTH, inflight=1, terminals=rid, cancelled=1)
    metrics = reactor.request_json(port, "GET", "/metrics")
    record["while_decode_held"] = metrics
    assert all(metrics[key] == value for key, value in expected.items()), (expected, metrics)
    record["release_ns"] = monotonic_ns()
    gate.release.set()


def stream(port, rid, case, prompt, limit, *, started=None, cancel_gate=None):
    tokens = []
    begin = monotonic_ns()
    record = dict(rid=rid, case=case, prompt=prompt, limit=limit, tokens=tokens, start_ns=begin)
    with reactor.generate(port, rid, prompt, limit) as response:
        while True:
            frame = reactor.read_event(response)
            assert frame and frame["id"] == rid, (rid, frame)
            if "finish_reason" in frame:
                reason = frame["finish_reason"]
                assert frame == {"id": rid, "finish_reason": reason}, frame
                assert reactor.read_event(response) is None and not response.read(1)
                break
            token = frame["token"]
            assert frame == {"id": rid, "token": token} and len(tokens) < limit, frame
            assert isinstance(token, int) and 0 <= token < 151936 and token not in EOS, token
            tokens.append(token)
            if len(tokens) == 1:
                record["ttft_ms"] = (monotonic_ns() - begin) / 1e6
                if started is not None:
                    started.set()
                if cancel_gate is not None:
                    cancel_held_decode(port, response, cancel_gate, record)
                    reason = "cancelled"
                    break
    record.update(reason=reason, latency_ms=(monotonic_ns() - begin) / 1e6)
    if cancel_gate is not None:
        assert reason == "cancelled" and len(tokens) == 1, record
    else:
        assert reason == ("length" if len(tokens) == limit else "stop"), record
    return record


def prompt(text, size):
    return list((text.encode() * size)[:size])


def exercise(port, report, cancel_gate):
    cases = report["requests"]
    base = prompt(" red blue green", 157)
    cold = stream(port, 1, "cold", base, 12)
    cases.append(cold)
    assert len(cold["tokens"]) == 12, cold
    # The last three inputs of the tenth page were produced on the decode lane.
    history = base + cold["tokens"]
    edges = reactor.request_json(port, "GET", "/cache")
    assert edges == [[i, history[i * WIDTH:(i + 1) * WIDTH]] for i in range(10)], edges
    cases.append(stream(port, 2, "warm", base, 12))
    cases.append(stream(port, 3, "append", history + prompt(" orange yellow", 9), 12))
    first = reactor.wait_metrics(port, **reactor.IDLE)
    assert (first["terminals"], first["hits"]) == (3, 144 + 160), first
    report["after_append"] = first

    # Submit both prefill streams once the short stream starts producing output.
    waves = [
        (" Monday Tuesday Wednesday", " gold silver copper", " cat dog horse"),
        (" north south east west", " apple pear plum", " one two three"),
    ]
    pool = ThreadPoolExecutor(max_workers=3)
    try:
        for wave, (short, long_a, long_b) in enumerate(waves):
            rid = 4 + 3 * wave
            prompts = [prompt(short, 37), prompt(long_a, 413), prompt(long_b, 541)]
            ready = Event()
            leader = pool.submit(stream, port, rid, "short", prompts[0], 32, started=ready)
            while not ready.wait(0.02):
                if leader.done() and not ready.is_set():
                    raise AssertionError(("short stream ended before first token", leader.result()))
            peers = [
                pool.submit(stream, port, rid + 1, "long_a", prompts[1], 12),
                pool.submit(stream, port, rid + 2, "long_b", prompts[2], 12),
            ]
            cases.extend(job.result() for job in [leader, *peers])
            reactor.wait_metrics(port, **reactor.IDLE)
    finally:
        # On deadline, let the host context close outstanding HTTP connections.
        pool.shutdown(wait=False, cancel_futures=True)

    retry = prompt(" spring summer autumn winter", 173)
    cases.append(stream(port, CANCEL_RID, "cancel", retry, 128, cancel_gate=cancel_gate))
    reactor.request_json(port, "DELETE", f"/generate/{CANCEL_RID}", status=404)
    with reactor.generate(port, CANCEL_RID, retry, 1, status=409):
        pass
    stopped = reactor.wait_metrics(port, **reactor.IDLE)
    assert (stopped["terminals"], stopped["cancelled"]) == (10, 1), stopped
    report["after_cancel"] = stopped
    cases.append(stream(port, 11, "recovery", retry, 12))
    final = reactor.wait_metrics(port, **reactor.IDLE)
    assert (final["terminals"], final["cancelled"], final["stale"]) == (len(cases), 1, 0), final
    report["final"] = final


def check_trace(batches, report):
    stages = defaultdict(list)
    tickets = set()
    for batch in sorted(batches, key=lambda b: b["host_start_ns"]):
        for row in batch["rows"]:
            rid = row["rid"]
            ticket = row["ticket"]
            assert ticket > 0 and ticket not in tickets, row
            tickets.add(ticket)
            if stages[rid]:
                _, previous, end = stages[rid][-1]
                assert end <= batch["host_start_ns"] and previous["ticket"] < ticket, (rid, batch)
            stages[rid].append((batch["lane"], row, batch["host_end_ns"]))
    assert set(stages) == {r["rid"] for r in report["requests"]}, stages.keys()
    for r in report["requests"]:
        steps = iter(stages[r["rid"]])
        r["hit_tokens"] = stages[r["rid"]][0][1]["start"]
        expected = {"warm": 144, "append": 160, "recovery": 160}.get(r["case"], 0)
        assert r["hit_tokens"] == expected, (r["case"], r["hit_tokens"], expected)
        pos = r["hit_tokens"]
        length = len(r["prompt"])
        for lane, row, _ in steps:
            assert row["start"] == pos, row
            prefill = pos < length
            assert lane == ("prefill" if prefill else "decode"), (lane, row)
            count = min(CHUNK, length - pos) if prefill else 1
            assert row["count"] == count, row
            pos += count
            if prefill or pos % WIDTH == 0:
                copy = next(steps, None)
                if copy is None and r["reason"] == "cancelled" and not prefill:
                    break
                assert copy and copy[0] == ("pd" if prefill else "dp"), (row, copy)
                size = count if prefill else WIDTH
                assert (copy[1]["start"], copy[1]["count"]) == (pos - size, size), (row, copy)
        outputs = len(r["tokens"])
        decodes = pos - length
        if r["reason"] == "cancelled":
            assert decodes == outputs == 1, (decodes, outputs)
            _, _, decode_end = stages[r["rid"]][-1]
            assert decode_end <= r["delete_ns"] <= r["ack_ns"] <= r["release_ns"], r
        else:
            assert decodes == outputs - (r["reason"] == "length"), (decodes, outputs)
    assert sum(r["hit_tokens"] for r in report["requests"]) == report["final"]["hits"]


def run(binary, trace, report):
    reactor.TIMEOUT = 1200
    report["host_mode"] = "--serve-pd-eager"
    with device_child(trace) as (ports, cancel_gate):
        with child(binary, report["host_mode"], "0", *ports, "--kv-events") as host:
            port = reactor.listen_port(host.stdout)
            reactor.TIMEOUT = 150
            exercise(port, report, cancel_gate)
            assert reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}

    batches = [json.loads(line) for line in trace.read_text().splitlines()]
    report["batch_counts"] = Counter(b["lane"] for b in batches)
    report["interval_overlap"] = overlap(batches, PD_LANES)
    report["timing_scope"] = "Loopback executor round trips before deliberate reply delays."
    check_trace(batches, report)
    cases = {r["rid"]: r for r in report["requests"]}
    report["oracle"] = "full-history checksum"
    for r in cases.values():
        count = len(r["tokens"]) if r["reason"] == "cancelled" else r["limit"]
        r["reference"] = reactor.expected_tokens(r["prompt"], count)
    assert len({tuple(cases[i]["reference"]) for i in range(4, 10)}) == 6
    report["mismatch_ids"] = [
        rid for rid, r in cases.items() if r["reference"] != r["tokens"]
    ]
    assert not report["mismatch_ids"], report["mismatch_ids"]
    assert cases[1]["tokens"] == cases[2]["tokens"], "cold and warm outputs diverged"
    report["passed"] = True


def run_cli(description, label, run_test):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", required=True, metavar="mock")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--deadline", type=float, default=510, help="wall deadline in seconds (default: 510)")
    args = parser.parse_args()
    if args.model != "mock":
        parser.error(f"this trace fixture accepts only --model mock. {description}")
    if not isfinite(args.deadline) or args.deadline <= 0:
        parser.error("--deadline must be a positive, finite number of seconds")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    trace = args.out.with_suffix(".trace.jsonl")
    report = dict(model=args.model, trace=trace.name,
                  deadline_seconds=args.deadline, passed=False, requests=[])

    def expire(_signum, _frame):
        raise TimeoutError(f"{label} test exceeded its {args.deadline:g}s wall deadline")

    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, args.deadline)
        run_test(args.binary.resolve(), trace, report)
    except BaseException as exc:
        report["passed"] = False
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "requests"}), flush=True)


if __name__ == "__main__":
    run_cli(__doc__, "PD", run)
