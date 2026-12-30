"""Isolated guest resource accounting with matched, verified support tickets."""
from contextlib import closing, contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from bench.engine_resources import delta, snapshot
from bench.native import (
    HOST, PORTS, WARMUP_REQUESTS, check_completion, completion, extraction,
    require, take_metrics, trial_plan,
)
from bench.native_run import baseline
from bench.run import BASE, OUT, inventory, module, server
from tests import reactor
from tests.executor import executor_command
from tests.native_frontend import process
from tests.native_qwen import ready
from tests.reactor_worker import child


def calibrate():
    # Check guest accounting for a worker thread, touched pages and a child.
    program = """
import subprocess, sys, threading, time
def burn():
    end = time.monotonic() + 0.7
    while time.monotonic() < end:
        pass
with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE) as idle:
    print(idle.pid, flush=True)
    input()
    pressure = bytearray(32 << 20)
    thread = threading.Thread(target=burn)
    thread.start()
    thread.join()
    print("done", flush=True)
    input()
"""
    with subprocess.Popen([sys.executable, "-c", program], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as probe:
        descendant = int(probe.stdout.readline())
        roots = {"probe": probe.pid}
        time.sleep(0.25)
        before = snapshot(roots)
        time.sleep(0.5)
        idle = snapshot(roots)
        print("go", file=probe.stdin, flush=True)
        require(probe.stdout.readline().strip() == "done", "CPU calibration failed")
        busy = snapshot(roots)
        print("exit", file=probe.stdin, flush=True)
        require(probe.wait(timeout=5) == 0, "calibration child failed")
    seen = all({p["pid"] for p in s["processes"]} == {probe.pid, descendant}
               for s in (before, idle, busy))
    return dict(before=before, idle=idle, busy=busy, descendant_seen=seen)


def framebuffer():
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
    ], text=True)
    return int(raw.strip())


@contextmanager
def engine(model, arm, label):
    if arm == "base":
        with server(label, baseline(model), BASE) as root:
            yield {"sglang": root.pid}
        return
    with child(*executor_command(model)) as worker:
        port = reactor.listen_port(worker.stdout, b"DEVICE")
        with child("./sgl", "--serve", str(PORTS["metrics"]), str(port)) as host:
            require(reactor.listen_port(host.stdout) == PORTS["metrics"], "unexpected host")
            with process("./front", str(PORTS["metrics"]), str(PORTS["candidate"]),
                         Path(model).name, model) as front:
                ready(PORTS["candidate"], front)
                yield {"model": worker.pid, "host": host.pid, "frontend": front.pid}
            reactor.request_json(PORTS["metrics"], "POST", "/drain", status=202)


def measure(arm, roots, sequence):
    def stats():
        if arm == "base":
            return None
        with closing(HTTPConnection(HOST, PORTS["metrics"], timeout=5)) as monitor:
            return take_metrics(monitor)

    traces = []
    epoch = time.perf_counter_ns()
    with closing(HTTPConnection(HOST, PORTS[arm], timeout=90)) as client:
        for i, q in enumerate(sequence):
            if i == WARMUP_REQUESTS:
                initial = stats()
                before = snapshot(roots, opening=True)
                start = time.monotonic_ns()
            trace = {}
            response = completion(client, q, trace, epoch)
            text, cached = check_completion(response, arm, i == 0, 8,
                                            shared=q.cached, prompt_size=q.prompt_size)
            require(q.answer == text, "incorrect order number")
            require(i == 0 or trace["connection_reused"], "lost warm connection")
            traces.append({"prompt_sha256": q.sha256, "answer": text, "cached": cached})
        elapsed = (time.monotonic_ns() - start) / 1e9
        after = snapshot(roots)
        final = stats()
    count = len(sequence) - WARMUP_REQUESTS
    if initial is not None:
        require(final["hits"] - initial["hits"] == sum(q.cached for q in sequence[WARMUP_REQUESTS:]),
                "wrong cumulative hit count")
        require(final["terminals"] - initial["terminals"] == count, "wrong terminal count")
        for k in ("cancelled", "stale"):
            require(final[k] == initial[k], f"unexpected {k}")
    return dict(elapsed=elapsed, requests=count, before=before, after=after,
                usage=delta(before, after, count), initial=initial, final=final,
                framebuffer_mib=framebuffer(), traces=traces)


def main(model):
    from transformers import AutoTokenizer

    OUT.mkdir(exist_ok=True)
    inventory("start")
    subprocess.run(module("unittest", "tests.native_bench", "tests.engine_resources"), check=True)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    schedule, count = trial_plan("confirm")
    queries = {p["pair"]: extraction(tokenizer, "confirm", p["pair"], count, 8)[1]
               for p in schedule if p["phase"] == "ab"}
    reactor.TIMEOUT = 500
    report = dict(calibration=calibrate(), launches=[], affinity=sorted(os.sched_getaffinity(0)),
                  settle_seconds=20)
    filepath = OUT / "resources.json"
    try:
        floor = framebuffer()
        for index, arm in enumerate(("base", "candidate", "candidate", "base")):
            label = f"{index}-{arm}"
            launch = dict(arm=arm, floor_mib=framebuffer(), windows={})
            report["launches"].append(launch)
            require(abs(launch["floor_mib"] - floor) <= 16, "GPU still allocated")
            with engine(model, arm, label) as roots:
                # Health can precede the startup of the compiler worker pool.
                time.sleep(report["settle_seconds"])
                for pair, sequence in queries.items():
                    sample = measure(arm, roots, sequence)
                    launch["windows"][pair] = sample
                    print(label, pair, sample["usage"]["cpu_ms_per_request"],
                          sample["usage"]["pss_mib"], sample["framebuffer_mib"], flush=True)
                idle = snapshot(roots, opening=True)
                time.sleep(1)
                launch["idle_one_second"] = delta(idle, snapshot(roots), 1)
            for _ in range(60):
                if abs(framebuffer() - floor) <= 16:
                    break
                time.sleep(0.25)
            launch["after_mib"] = framebuffer()
            require(abs(launch["after_mib"] - floor) <= 16, "GPU teardown failed")
        report["complete"] = True
    finally:
        filepath.write_text(json.dumps(report, indent=2))
    inventory("end")


if __name__ == "__main__":
    main(sys.argv[1])
