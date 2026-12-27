"""Loopback device migration checks. Same host executable, fresh device incarnations.

This is an integration smoke and a serial warm-prefix comparison, not a proof of
quiescence, a physical DMA trace or an independent numerical reference for Qwen.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import select
import socket
import struct
import sys
from threading import Event
from time import monotonic_ns
from uuid import uuid4

from bench import native
from bench.compare import order_for, p95
from serving.compute_worker import REPLY
from tests import pd_replay, reactor
from tests.reactor_worker import child

MODES = {
    "compute": ("serving.compute_worker", "--serve", 1),
    "tier": ("serving.tier_device", "--serve-hicache", 3),
    "spec": ("serving.spec_device", "--serve-spec", 1),
    "pd": ("serving.pd_device", "--serve-pd-eager", 4),
}


class MockTokenizer:
    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        return [int.from_bytes(word.encode()) % 65521 for word in re.findall(r"[A-Za-z]+|[^A-Za-z]", text)]


class ReplyGate:
    """Hold a worker reply across admission or Stop, independent of device speed."""

    IMPORT = struct.Struct("<QQQ")

    def __init__(self):
        self.open = Event()
        self.open.set()
        self.held = Event()

    @contextmanager
    def pause(self, *, imported=None):
        self.expected = imported
        self.receipt = None
        self.held.clear()
        self.open.clear()
        try:
            yield
        finally:
            self.open.set()

    def wait(self):
        assert self.held.wait(15), "expected a worker receipt"
        if self.expected is not None:
            ticket, generation, success = self.receipt
            assert ticket and generation and success == self.expected, self.receipt
        return self.receipt

    def forward(self, worker, chunk):
        if not self.open.is_set():
            if self.expected is not None:
                # One outstanding import. A partial read is insufficient to
                # distinguish a successful installation from a miss.
                while len(chunk) < self.IMPORT.size:
                    assert select.select([worker], [], [], 10)[0], "incomplete import reply"
                    part = worker.recv(self.IMPORT.size - len(chunk))
                    assert part, "truncated import receipt"
                    chunk += part
                self.receipt = self.IMPORT.unpack(chunk)
            self.held.set()
            assert self.open.wait(30), "worker reply was never released"
        return chunk


def observe(listener, target, stop, receipts, gate):
    """Relay one lane, recording transfer tickets or gating mock forward replies."""
    while not select.select([listener], [], [], 0.1)[0]:
        if stop.is_set():
            return
    with listener.accept()[0] as host, socket.create_connection((reactor.HOST, target)) as worker:
        for link in (host, worker):
            link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        replies = bytearray()
        while True:
            source = select.select([host, worker], [], [])[0][0]
            chunk = source.recv(65536)
            if not chunk:
                break
            if source is worker:
                if gate is not None:
                    chunk = gate.forward(worker, chunk)
                else:
                    replies.extend(chunk)
                host.sendall(chunk)
            else:
                worker.sendall(chunk)
        if gate is not None:
            return
        assert len(replies) >= 20 and replies[:4] == b"RDY3", replies[:20]
        for rid, ticket, token, eos in REPLY.iter_unpack(replies[20:]):
            assert rid and ticket and (token, eos) == (0, 0)
            receipts.append([rid, ticket])


@contextmanager
def watch_reply(ports, lane):
    selected = [ports[lane]]
    with watch_lanes(selected, {}, mock=True, split=False) as gate:
        ports[lane] = selected[0]
        yield gate


@contextmanager
def watch_lanes(ports, arm, mock, split):
    stop = Event()
    jobs = []
    gate = ReplyGate() if mock else None
    lanes = [0] if mock else []
    if split:
        lanes.extend((2, 3))
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=3) as pool:
        try:
            for i in lanes:
                listener = stack.enter_context(socket.socket())
                listener.bind((reactor.HOST, 0))
                listener.listen(1)
                receipts = arm.setdefault("pd" if i == 2 else "dp", []) if i else None
                jobs.append(pool.submit(observe, listener, ports[i], stop, receipts, gate if i == 0 else None))
                ports[i] = listener.getsockname()[1]
            yield gate
        finally:
            stop.set()
    for job in jobs:
        job.result()
    if not split:
        return
    # The 157-token cold prompt has two prefill chunks. Decode completes page ten.
    for lane, expected in (("pd", 2), ("dp", 1)):
        assert sum(rid == 1 for rid, _ in arm[lane]) == expected, arm[lane]
    tickets = [ticket for _, ticket in arm["pd"] + arm["dp"]]
    assert len(set(tickets)) == len(tickets)


@contextmanager
def server(args, report, name):
    module, flag, count = MODES[args.mode]
    command = [sys.executable, "-B", "-m", module]
    if name == "native":
        command = [str(args.worker), "--mode", args.mode]
    command.extend(["--model", args.model])
    arm = report["arms"][name] = dict(command=command, host_mode=flag, requests=[], checkpoints={}, blocks=[])
    worker = host = None
    try:
        with ExitStack() as stack:
            worker = stack.enter_context(child(*command))
            assert select.select([worker.stdout], [], [], 500)[0], "device startup timeout"
            line = worker.stdout.readline(128).decode("ascii").split()
            assert line[:1] == ["DEVICE"] and len(line) == count + 1, (
                "invalid device startup", line, worker.poll(),
            )
            ports = list(map(int, line[1:]))
            assert len(set(ports)) == count and all(0 < p < 65536 for p in ports), ports
            if args.replay_pd:
                stack.enter_context(pd_replay.record(ports, report))
            elif args.diagnose_pd:
                stack.enter_context(pd_replay.record(ports, arm))
            gate = stack.enter_context(watch_lanes(ports, arm, args.model == "mock", args.mode == "pd"))
            host = stack.enter_context(child(args.binary, flag, "0", *map(str, ports), "--kv-events"))
            reactor.TIMEOUT = 500
            port = reactor.listen_port(host.stdout)
            reactor.TIMEOUT = 125
            yield port, arm, gate
            assert reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}
    finally:
        arm["worker_exit"] = worker.returncode if worker else None
        arm["host_exit"] = host.returncode if host else None


def stream(port, record, response, start, cancel=False):
    rid, limit = record["rid"], record["limit"]
    times, tokens = record["read_ms"], record["tokens"]
    while True:
        frame = reactor.read_event(response)
        assert frame and frame.get("id") == rid, (rid, frame)
        if "finish_reason" in frame:
            record["finish"] = frame["finish_reason"]
            assert frame == {"id": rid, "finish_reason": "cancelled" if cancel else "length"}, frame
            assert reactor.read_event(response) is None and not response.read(1)
            break
        token = frame["token"]
        assert frame == {"id": rid, "token": token} and type(token) is int
        assert 0 <= token < 151936 and token not in (151643, 151645) and len(tokens) < limit
        tokens.append(token)
        times.append((monotonic_ns() - start) / 1e6)
        if cancel and len(tokens) == 1:
            assert reactor.request_json(port, "DELETE", f"/generate/{rid}") == {"cancelled": True}
    record["latency_ms"] = (monotonic_ns() - start) / 1e6
    if cancel:
        assert 0 < len(tokens) < limit
        reactor.request_json(port, "DELETE", f"/generate/{rid}", status=404)
    else:
        assert len(tokens) == limit
    return tokens


def submit(stack, port, records, case, prompt, limit):
    rid = len(records) + 1
    record = dict(rid=rid, case=case, prompt=prompt, limit=limit, tokens=[], read_ms=[])
    records.append(record)
    start = monotonic_ns()
    response = stack.enter_context(reactor.generate(port, rid, prompt, limit))
    return port, record, response, start


def sample(port, records, case, prompt, limit=12, *, cancel=False):
    with ExitStack() as stack:
        return stream(*submit(stack, port, records, case, prompt, limit), cancel=cancel)


def idle(port, arm, mode):
    rows = arm["requests"]
    stats = reactor.wait_metrics(port, **reactor.IDLE, **({"dma": 0} if mode == "tier" else {}))
    assert stats["terminals"] == len(rows) and stats["stale"] == 0, stats
    assert stats["cancelled"] == sum(r["finish"] == "cancelled" for r in rows), stats
    return stats


def exercise(args, encode, tickets, port, arm, gate):
    rows, checks = arm["requests"], arm["checkpoints"]

    def checkpoint(name):
        checks[name] = idle(port, arm, args.mode)
        return checks[name]

    def drop():
        assert reactor.request_json(port, "POST", "/drop_gpu") == {"dropped": True}
        assert reactor.request_json(port, "GET", "/cache") == []

    def repeat(text, n):
        return encode(text * n)[:n]

    base = repeat(" red blue green", 157)
    cold = sample(port, rows, "cold", base)
    history = base + cold
    assert checkpoint("cold")["hits"] == 0
    edges = reactor.request_json(port, "GET", "/cache")
    assert edges == [[i, history[16 * i:16 * (i + 1)]] for i in range(10)], edges
    if args.mode == "tier":
        assert checks["cold"]["spills"] == checks["cold"]["cpu_cached"] == 10
        drop()
        # Reuse the former GPU slots for another prefix before restoring.
        sample(port, rows, "overwrite", repeat(" gold silver copper", 193), 8)
        before = checkpoint("overwritten")
        drop()
        restored = sample(port, rows, "restore", base)
        after = checkpoint("restored")
        assert after["restores"] - before["restores"] == 9 and after["hits"] == 0
        assert restored == cold, (restored, cold)
    warm = sample(port, rows, "warm", base)
    assert checkpoint("warm")["hits"] == 144
    assert warm == cold, (warm, cold)
    sample(port, rows, "append", history)
    assert checkpoint("append")["hits"] == 144 + 160

    if args.mode == "spec":
        before = checks["append"]
        sample(port, rows, "reject", encode("Count upwards: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,"))
        after = checkpoint("rollback")
        proposed = after["spec_proposed"] - before["spec_proposed"]
        accepted = after["spec_accepted"] - before["spec_accepted"]
        assert proposed > accepted >= 0 and after["spec_rounds"] > before["spec_rounds"], after

    for i, query in enumerate(tickets):
        answer = sample(port, rows, f"ticket{i}", json.loads(query.body)["prompt"], 8)
        if args.model != "mock":
            rows[-1]["order_correct"] = answer == encode(query.answer)
        # Have several independent streams outstanding before reading any to EOF.
        with ExitStack() as stack:
            with gate.pause() if gate else nullcontext():
                wave = [
                    submit(stack, port, rows, f"wave{i}.{j}", repeat(text, n + i % 16), 16)
                    for j, (text, n) in enumerate((
                        (" Monday Tuesday Wednesday", 49), (" north east south west", 133),
                        (" apple pear plum", 173),
                    ))
                ]
                if gate:
                    assert gate.held.wait(10), "no worker reply during concurrent wave"
            for call in wave:
                stream(*call)
        checkpoint(f"wave{i}")
        retry = repeat(" spring summer autumn winter", 173 + i % 16)
        if gate:
            with ExitStack() as stack, gate.pause():
                _, row, response, _ = submit(stack, port, rows, "cancel", retry, 128)
                assert gate.held.wait(10), "no worker reply before Stop"
                rid = row["rid"]
                assert reactor.request_json(port, "DELETE", f"/generate/{rid}") == {"cancelled": True}
                reactor.finish(response, rid, "cancelled")
                row["finish"] = "cancelled"
                stopped = row["tokens"]
                held = reactor.request_json(port, "GET", "/metrics")
                assert held["inflight"] and held["pinned"], held
        else:
            stopped = sample(port, rows, "cancel", retry, 128, cancel=True)
        checkpoint(f"cancel{i}")
        with reactor.generate(port, len(rows), retry, 8, status=409):
            pass
        recovery = sample(port, rows, "recovery", retry, 16)
        assert stopped == recovery[:len(stopped)], (stopped, recovery)
        recovered = checkpoint(f"recovery{i}")
        assert recovered["max_batch"] >= 2, "soak failed to batch"


def exact(args, arm, oracle=None, *, start=0):
    rows = arm["requests"]
    for i in range(start, len(rows)):
        row = rows[i]
        if args.model == "mock":
            expected = reactor.expected_tokens(row["prompt"], len(row["tokens"]))
            assert row["tokens"] == expected, (row["rid"], expected, row["tokens"])
        if oracle is None:
            continue
        ref = oracle["requests"][i]
        for key in ("case", "rid", "prompt", "limit", "finish"):
            assert ref[key] == row[key], (row["rid"], key, ref[key], row[key])
        # Stop can race already queued frames. Every delivered ID was checked
        # against this arm's full recovery, which itself must match exactly.
        if row["finish"] != "cancelled":
            assert ref["tokens"] == row["tokens"], (row["rid"], ref["tokens"], row["tokens"])


def benchmark(pair, port, arm, workload):
    plan, queries = workload
    rows = arm["requests"]
    block = dict(pair=pair, start=len(rows) + 1)
    arm["blocks"].append(block)
    for query in queries[:native.WARMUP_REQUESTS]:
        sample(port, rows, "prime", json.loads(query.body)["prompt"], 8)
    before = idle(port, arm, "compute")
    prompts = [json.loads(q.body)["prompt"] for q in queries[native.WARMUP_REQUESTS:]]
    first = len(rows)
    start = monotonic_ns()
    for prompt in prompts:
        sample(port, rows, "measure", prompt, 8)
    elapsed = (monotonic_ns() - start) / 1e9
    after = idle(port, arm, "compute")
    hits = after["hits"] - before["hits"]
    measured = rows[first:]
    output = sum(len(row["tokens"]) for row in measured)
    block.update(seconds=elapsed, output_tokens=output, output_tokens_per_s=output / elapsed,
                 cached_tokens=hits, measured_rids=[row["rid"] for row in measured])
    assert hits == plan["cached"] * len(prompts) > 0, block
    assert len({tuple(row["tokens"]) for row in measured}) > 1, "identical continuations"


def timings(arm, answers):
    rows = [r for r in arm["requests"] if r["case"] == "measure"]
    seconds = sum(b["seconds"] for b in arm["blocks"])
    output = sum(len(r["tokens"]) for r in rows)
    gaps = [y - x for r in rows for x, y in zip(r["read_ms"], r["read_ms"][1:])]
    stats = dict(requests=len(rows), seconds=seconds, output_tokens=output,
                 output_tokens_per_s=output / seconds, p95_itl_ms=p95(gaps),
                 p95_ttft_ms=p95([r["read_ms"][0] for r in rows]),
                 p95_latency_ms=p95([r["latency_ms"] for r in rows]))
    if answers:
        # A shared wrong answer is a model-quality failure even if both
        # devices emitted identical IDs. Keep this outside the parity gate.
        stats["correct_orders"] = sum(r["tokens"] == a for r, a in zip(rows, answers, strict=True))
        stats["all_orders_correct"] = stats["correct_orders"] == len(rows)
    return stats


def save(args, report):
    tmp = args.report.with_name(f".{args.report.name}.{report['run_id']}.tmp")
    tmp.write_text(json.dumps(report) + "\n")
    tmp.replace(args.report)


def diagnose_pd(args, report, encode, tickets):
    """Two independent Python schedules, then one fresh serialized replay per schedule."""
    checks, arms = report["checks"], report["arms"]
    for name in ("control", "python"):
        report["stage"] = f"capture {name} split"
        save(args, report)
        with server(args, report, name) as (port, arm, gate):
            exercise(args, encode, tickets, port, arm, gate)
            arm["final"] = idle(port, arm, args.mode)
        pd_replay.summarize(arm)
    checks["mechanism"] = checks["drain"] = checks["cancellation_recovery"] = True
    difference = report["first_difference"] = pd_replay.first_difference(arms["control"], arms["python"])
    for name, other in (("control", "python"), ("python", "control")):
        report["stage"] = f"replay {name} split"
        arm = arms[name]
        outcome = arm["reference_replay"] = {}
        margin = None
        if args.pd_margins and difference:
            target = difference[name]
            margin = outcome["margin"] = dict(
                index=target["index"], row=target["row"], ticket=target["ticket"],
                observed=target["token"], other=difference[other]["token"],
            )
        save(args, report)
        try:
            pd_replay.replay(args.model, arm, margin=margin)
        except pd_replay.ReplayMismatch as exc:
            outcome["first_mismatch"] = exc.detail
        except Exception as exc:
            # A failed reference must not discard the other schedule or obscure live divergence.
            outcome["error"] = repr(exc)
        else:
            checks[f"{name}_replay"] = True
            outcome["matched_batches"] = len(arm["batches"])
        save(args, report)
    report["stage"] = "independent Python controls"
    exact(args, arms["control"])
    exact(args, arms["python"], arms["control"])
    checks["control_repeat"] = True
    report["stage"] = "verify both reference replays"


def run(args, report):
    if args.model == "mock":
        tokenizer = MockTokenizer()
    else:
        import torch
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        report["cuda_visible_devices"] = os.getenv("CUDA_VISIBLE_DEVICES")
        report["cuda"] = [str(torch.cuda.get_device_properties(i))
                          for i in range(2 if args.mode == "pd" else 1)]

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    checks = report["checks"]
    schedule = report["orders"]
    report["soak_workload"], queries = native.extraction(tokenizer, "pilot", "soak", args.rounds, 8)
    tickets = queries[native.WARMUP_REQUESTS:]
    assert len(tickets) == args.rounds
    if args.diagnose_pd:
        diagnose_pd(args, report, encode, tickets)
        return
    if args.replay_pd:
        report["stage"] = "capture native split"
        with server(args, report, "native") as (port, candidate, gate):
            exercise(args, encode, tickets, port, candidate, gate)
            exact(args, candidate)
            candidate["final"] = idle(port, candidate, args.mode)
        checks["mechanism"] = checks["drain"] = checks["cancellation_recovery"] = True
        for step, check in enumerate(("parity", "control_repeat"), 1):
            report["stage"] = f"reference replay {step}"
            save(args, report)
            pd_replay.replay(args.model, report)
            checks[check] = True
        return
    workloads = [native.extraction(tokenizer, "pilot", f"ab-{i:02d}", 4 if args.rounds == 1 else 8, 8)
                 for i in range(len(schedule))]
    report["workloads"] = [plan for plan, _ in workloads]
    report["stage"] = "python control"
    save(args, report)
    with server(args, report, "control") as (port, control, gate):
        exercise(args, encode, tickets, port, control, gate)
        exact(args, control)
        n = len(control["requests"])
        for i, workload in enumerate(workloads):
            report["stage"] = f"python control {i}"
            save(args, report)
            start = len(control["requests"])
            benchmark(i, port, control, workload)
            exact(args, control, start=start)
        control["final"] = idle(port, control, args.mode)
    report["stage"] = "python repeat"
    save(args, report)
    with server(args, report, "python") as (base, baseline, gate):
        exercise(args, encode, tickets, base, baseline, gate)
        assert n == len(baseline["requests"])
        exact(args, baseline, control)
        checks["control_repeat"] = True
        report["stage"] = "native parity"
        save(args, report)
        with server(args, report, "native") as (other, candidate, gate):
            exercise(args, encode, tickets, other, candidate, gate)
            assert n == len(candidate["requests"])
            exact(args, candidate, control)
            checks["cancellation_recovery"] = True
            servers = {"python": (base, baseline), "native": (other, candidate)}
            for i, order in enumerate(schedule):
                for name in order:
                    report["stage"] = f"warm comparison {i} {name}"
                    benchmark(i, *servers[name], workloads[i])
                report["stage"] = f"python repeat {i}"
                checks["control_repeat"] = False
                exact(args, baseline, control, start=n)
                checks["control_repeat"] = True
                report["stage"] = f"native parity {i}"
                exact(args, candidate, control, start=n)
                n = len(baseline["requests"])
                assert n == len(candidate["requests"])
                save(args, report)
            assert n == len(control["requests"])
            for port, arm in servers.values():
                arm["final"] = idle(port, arm, args.mode)
            checks["parity"] = True
            report["stage"] = "drain and verify transfer receipts"
    checks["mechanism"] = checks["drain"] = True
    if schedule:
        answers = [] if args.model == "mock" else [
            encode(q.answer) for _, queries in workloads for q in queries[native.WARMUP_REQUESTS:]
        ]
        report["warm_serial_sse"] = {name: timings(a, answers) for name, (_, a) in servers.items()}
        checks["balanced_benchmark"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--replay-pd", action="store_true",
                       help="compare split worker replies on one captured schedule")
    split.add_argument("--diagnose-pd", action="store_true",
                       help="capture two independent Python controls and replay each on fresh pools")
    parser.add_argument("--pd-margins", action="store_true",
                        help="measure logits at the first divergent token during diagnostic Qwen replays")
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if (args.replay_pd or args.diagnose_pd) and args.mode != "pd":
        parser.error("split replay and diagnostics require --mode pd")
    if args.pd_margins and (not args.diagnose_pd or args.model == "mock"):
        parser.error("--pd-margins requires --diagnose-pd and a real model")
    if not args.worker and not args.diagnose_pd:
        parser.error("--worker required outside --diagnose-pd")
    if not __debug__ or args.rounds < 1:
        parser.error("assertions and at least one round required")
    args.binary = args.binary.resolve()
    if args.worker:
        args.worker = args.worker.resolve()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    orders = order_for("device-v1", ("python", "native"), args.rounds * 2) if args.mode == "compute" else []
    checks = dict.fromkeys(("control_repeat", "mechanism", "cancellation_recovery", "parity", "drain"), False)
    if args.diagnose_pd:
        del checks["parity"]
        checks.update(control_replay=False, python_replay=False)
    if orders:
        checks["balanced_benchmark"] = False
    report = dict(run_id=uuid4().hex, mode=args.mode, rounds=args.rounds, model=args.model,
                  scope="checksum" if args.model == "mock" else "Qwen3-0.6B device migration",
                  replay_pd=args.replay_pd, orders=orders, checks=checks, arms={}, exit_code=None)
    files = [args.binary, Path(__file__)]
    if args.diagnose_pd:
        report.update(diagnose_pd=True, pd_margins=args.pd_margins,
                      scope="checksum" if args.model == "mock" else "Qwen3-0.6B Python split repeatability")
        files.append(Path(pd_replay.__file__))
    else:
        files.append(args.worker)
    try:
        report["sha256"] = {str(file): hashlib.sha256(file.read_bytes()).hexdigest() for file in files}
        run(args, report)
        assert all(checks.values()), checks
        report.update(exit_code=0, stage="complete")
    except BaseException as exc:
        report.update(exit_code=1, error=repr(exc))
        raise
    finally:
        save(args, report)
        print(json.dumps({k: report.get(k) for k in ("run_id", "stage", "checks", "warm_serial_sse")}))


if __name__ == "__main__":
    main()
