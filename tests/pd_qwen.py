"""Exercise the four-lane Rattle host with mock pools or two CUDA Qwen3 workers."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
from threading import Event
from time import monotonic_ns

from serving import pd_device
from serving.driver import Row
from tests import reactor
from tests.reactor_worker import child

WIDTH = 16
CHUNK = 128
PAGES = 256
CANCEL_RID = 10
GATE_TIMEOUT = 30


def run_device(model, trace, gate_fd):
    with socket.socket(fileno=gate_fd) as gate, trace.open("w", encoding="utf-8") as trace_file:
        gate.settimeout(GATE_TIMEOUT)

        class HeldDecodeTrace(pd_device._Trace):
            held = False

            def record(self, lane, rows, started, marks):
                super().record(lane, rows, started, marks)
                if self.held or lane != "decode" or not any(row.rid == CANCEL_RID for row in rows):
                    return
                self.held = True
                # _lane writes the device reply after record() returns.
                gate.sendall(b"H")
                release = gate.recv(1)
                assert release == b"R", "missing release for held decode reply"

        pd_device.serve(model, HeldDecodeTrace(trace_file))


@contextmanager
def device_child(model, trace):
    gate, device_gate = socket.socketpair()
    with gate, device_gate:
        gate.settimeout(GATE_TIMEOUT)
        fd = device_gate.fileno()
        worker = subprocess.Popen(
            [sys.executable, "-B", "-m", "tests.pd_qwen", "_device", str(fd), model, trace],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, bufsize=0, pass_fds=(fd,),
        )
        try:
            device_gate.close()
            yield worker, gate
            code = worker.wait(timeout=10)
            assert code == 0, ("PD device worker failed", code)
        finally:
            try:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait(timeout=10)
            finally:
                worker.stdout.close()


def cancel_held_decode(port, response, gate, record):
    held = gate.recv(1)
    assert held == b"H", "missing held decode reply"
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
    gate.sendall(b"R")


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
            assert isinstance(token, int) and 0 <= token < 151936 and token not in pd_device.EOS, token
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


def exercise(port, model, report, cancel_gate):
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


def overlap(batches, real):
    """Compare host calls or same-device stream spans. Spans can include launch gaps."""
    expected = {"prefill": [(0, "forward")], "decode": [(1, "forward")]}
    for src, lane in enumerate(("pd", "dp")):
        expected[lane] = [(src, "gather"), (src, "d2h"), (1 - src, "h2d"), (1 - src, "scatter")]
    spans = defaultdict(list)
    for line, batch in enumerate(batches, 1):
        lane = batch["lane"]
        start, end = batch["host_start_ns"], batch["host_end_ns"]
        assert start <= end and batch["rows"] and lane in pd_device.LANES, batch
        spans["host"].append((line, lane, start, end))
        marks = batch["cuda"]
        stages = [(m["device"], m["stage"]) for m in marks]
        assert stages == (expected[lane] if real else []), batch
        for mark in marks:
            start, end = mark["start_ms"], mark["end_ms"]
            assert 0 <= start <= end, mark
            spans[f"cuda:{mark['device']}"].append((line, lane + "." + mark["stage"], start, end))
    if real:
        assert spans.keys() == {"host", "cuda:0", "cuda:1"}, spans.keys()
    result = {}
    for clock, intervals in spans.items():
        pairs = {}
        for (i, a, left, right), (j, b, begin, end) in combinations(intervals, 2):
            shared = min(right, end) - max(left, begin)
            if i == j or shared <= 0:
                continue
            key = " + ".join(sorted((a, b)))
            duration = shared / 1e6 if clock == "host" else shared
            pair = pairs.setdefault(key, dict(count=0, max_ms=0))
            pair["count"] += 1
            if duration > pair["max_ms"]:
                pair.update(max_ms=duration, trace_lines=[i, j])
        result[clock] = pairs
    return result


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


def replay(model, batches, cases):
    """Replay actual compute batch shapes on one GPU with fresh private KV per request."""
    import torch

    from serving.qwen import Qwen

    with torch.inference_mode():
        worker = Qwen(model, PAGES, WIDTH)
        pages = {}
        offset = 0
        for r in cases.values():
            size = (len(r["prompt"]) + r["limit"] + WIDTH - 1) // WIDTH
            pages[r["rid"]] = list(range(offset, offset + size))
            offset += size
            r["reference"] = []
            r["mismatches"] = []
        assert offset <= PAGES, offset
        for batch in sorted(batches, key=lambda b: b["host_start_ns"]):
            if batch["lane"] not in ("prefill", "decode"):
                continue
            rows = []
            for entry in batch["rows"]:
                rid, pos, ticket = entry["rid"], entry["start"], entry["ticket"]
                r = cases[rid]
                # Rebuild every hit from its own prompt, without any cross-request reuse.
                if pos == r["hit_tokens"]:
                    for i in range(0, pos, CHUNK):
                        prefix = r["prompt"][i:min(i + CHUNK, pos)]
                        worker.forward([Row(rid, ticket, i, pages[rid], prefix)])
                history = r["prompt"] + r["tokens"]
                tokens = history[pos:pos + entry["count"]]
                assert len(tokens) == entry["count"], (rid, pos)
                rows.append(Row(rid, ticket, pos, pages[rid], tokens))
            predicted = worker.forward(rows)
            for i, (row, token) in enumerate(zip(rows, predicted, strict=True)):
                r = cases[row.rid]
                index = row.start + len(row.tokens) - len(r["prompt"])
                if index < 0 or (r["reason"] == "cancelled" and index == len(r["tokens"])):
                    continue
                assert index == len(r["reference"])
                if index == len(r["tokens"]):
                    assert r["reason"] == "stop"
                    r["reference_stop"] = token
                    if token not in pd_device.EOS:
                        r["mismatches"].append(dict(index=index, expected=token, observed="stop"))
                    continue
                r["reference"].append(token)
                observed = r["tokens"][index]
                if observed != token:
                    logits = worker.last_logits[i].float()
                    gap = (logits[token] - logits[observed]).item()
                    r["mismatches"].append(dict(index=index, expected=token, observed=observed,
                                                 reference_logit_gap=gap))
        torch.cuda.synchronize()


def run(binary, model, trace, report):
    reactor.TIMEOUT = 1200
    with device_child(model, trace) as (worker, cancel_gate):
        assert select.select([worker.stdout], [], [], reactor.TIMEOUT)[0], "missing device ports"
        tag, *ports = worker.stdout.readline(128).decode().split()
        assert tag == "DEVICE" and len(ports) == len(set(ports)) == 4, ports
        with child(binary, "--serve-pd", "0", *ports, "--kv-events") as host:
            port = reactor.listen_port(host.stdout)
            reactor.TIMEOUT = 150
            exercise(port, model, report, cancel_gate)
            assert reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}

    batches = [json.loads(line) for line in trace.read_text().splitlines()]
    report["batch_counts"] = Counter(b["lane"] for b in batches)
    report["interval_overlap"] = overlap(batches, model != "mock")
    check_trace(batches, report)
    cases = {r["rid"]: r for r in report["requests"]}
    if model == "mock":
        report["oracle"] = "full-history checksum"
        for r in cases.values():
            count = len(r["tokens"]) if r["reason"] == "cancelled" else r["limit"]
            r["reference"] = reactor.expected_tokens(r["prompt"], count)
        assert len({tuple(cases[i]["reference"]) for i in range(4, 10)}) == 6
    else:
        report["oracle"] = "single GPU Qwen, private KV, replayed compute shapes and observed inputs"
        replay(model, batches, cases)
    report["mismatch_ids"] = [
        rid for rid, r in cases.items() if r["reference"] != r["tokens"] or r.get("mismatches")
    ]
    assert not report["mismatch_ids"], report["mismatch_ids"]
    assert cases[1]["tokens"] == cases[2]["tokens"], "cold and warm outputs diverged"
    report["passed"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", required=True, help="mock or local Qwen3-0.6B directory")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--deadline", type=float, default=510, help="wall deadline in seconds (default: 510)")
    args = parser.parse_args()
    if not isfinite(args.deadline) or args.deadline <= 0:
        parser.error("--deadline must be a positive, finite number of seconds")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    trace = args.out.with_suffix(".trace.jsonl")
    report = dict(model="mock" if args.model == "mock" else "Qwen3-0.6B", trace=trace.name,
                  deadline_seconds=args.deadline, passed=False, requests=[])

    def expire(_signum, _frame):
        raise TimeoutError(f"PD test exceeded its {args.deadline:g}s wall deadline")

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
    print(json.dumps({key: value for key, value in report.items() if key != "requests"}), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_device"]:
        _, _, fd, model, trace = sys.argv
        run_device(model, Path(trace), int(fd))
    else:
        main()
