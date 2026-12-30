"""Same-host, single-L4 launch for warm HTTP completions."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from bench.compare import write_json
from bench.scale import ROW_CHUNK, batch_budget
from bench.native import require
from bench.run import BASE, OUT, inventory, module, server
from tests import reactor
from tests.executor import executor_command
from tests.native_frontend import process
from tests.native_qwen import ready
from tests.reactor_worker import child


SCALE = ("scale", "scale-smoke")


def measure(model, pilot, output_tokens):
    out = OUT / ("pilot" if pilot else "confirm")
    budget = "8" if output_tokens == "tickets" else output_tokens
    args = module("bench.native", "--model", model, "--out", str(out), "--output-tokens", budget)
    if output_tokens == "tickets":
        args.append("--tickets")
    if pilot:
        args.append("--pilot")
    subprocess.run(args, check=True, timeout=420)
    return json.loads((out / "summary.json").read_text())


def baseline(model, prefill=ROW_CHUNK):
    return module("sglang.launch_server", "--model-path", model, "--served-model-name", Path(model).name,
                  "--host", "127.0.0.1", "--port", "30000", "--tp", "1",
                  "--dtype", "bfloat16", "--mem-fraction-static", "0.35",
                  "--cuda-graph-max-bs", "8", "--max-running-requests", "8",
                  "--max-total-tokens", "4096", "--page-size", "16", "--chunked-prefill-size", str(prefill),
                  "--context-length", "1152", "--attention-backend", "flashinfer", "--enable-cache-report")


@contextmanager
def device(model, report):
    command = executor_command(model)
    if report is None:
        with child(*command) as worker:
            yield worker
        return

    binaries = {"executor": command[0], "front": "front", "sgl": "sgl"}
    report.update(command=command, sha256={name: hashlib.sha256(Path(binary).read_bytes()).hexdigest()
                                         for name, binary in binaries.items()})
    with (OUT / "executor.log").open("wb") as log, subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, bufsize=0
    ) as worker:
        try:
            yield worker
            require(worker.wait(timeout=20) == 0, "native executor failed")
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait(timeout=10)
            report["worker_exit"] = worker.returncode


def validate_device(report, log, pilot):
    receipts = re.findall(r"^device receipts forward=(\d+) decode=0 pd=0 dp=0 spill=0 restore=0 scrub=0$",
                          log, re.MULTILINE)
    require(len(receipts) == 1, "missing or invalid compute receipt")
    report["forward_rows"] = int(receipts[0])
    plans = json.loads((pilot / "manifest.json").read_text())["schedule"]
    workload = [json.loads(row) for row in (pilot / "workload.jsonl").read_text().splitlines()]
    expected = dict(hits=0, terminals=0, cancelled=0, stale=0, **reactor.IDLE)
    rows = 0
    for plan, record in zip(plans, workload, strict=True):
        require(plan["pair"] == record["pair"], "unexpected workload order")
        if plan["phase"] != "ab":
            continue
        for index, request in enumerate(record["requests"]):
            hits = record["cached"] if index else 0
            # The last 128-token prefill chunk predicts the first output.
            rows += (request["tokens"] - hits + ROW_CHUNK - 1) // ROW_CHUNK + plan["output_tokens"] - 1
            expected["hits"] += hits
            expected["terminals"] += 1
    report["expected_forward_rows"] = rows
    require(rows > 0 and report["forward_rows"] == rows, "wrong native forward row count")
    final = report["final_metrics"]
    require(all(final.get(k) == v for k, v in expected.items()), "incorrect final host accounting")
    clients = max(plan["clients"] for plan in plans)
    require(min(2, clients) <= final["max_batch"] <= clients, "unexpected peak Rattle batch size")
    require(report["host_exit"] == report["worker_exit"] == 0 and report["drain"] == {"draining": True},
            "host or worker did not drain")


def benchmark(model, output_tokens, report):
    inventory("start")
    suites = ["tests.native_bench"]
    if report is not None:
        suites.append("tests.scale")
    subprocess.run(module("unittest", *suites), check=True)
    base = baseline(model, batch_budget(output_tokens == "scale-smoke")) if report is not None else baseline(model)
    reactor.TIMEOUT = 500
    with device(model, report) as worker:
        port = reactor.listen_port(worker.stdout, b"DEVICE")
        with child("./sgl", "--serve", "30002", str(port)) as host:
            require(reactor.listen_port(host.stdout) == 30002, "unexpected host port")
            with process("./front", "30002", "30001", Path(model).name, model) as front:
                ready(30001, front)
                with server("baseline", base, BASE):
                    inventory("ready")
                    (OUT / "placement.json").write_text(json.dumps({
                        "allowed": sorted(os.sched_getaffinity(0)),
                        "worker": sorted(os.sched_getaffinity(worker.pid)),
                        "reactor": sorted(os.sched_getaffinity(host.pid)),
                        "frontend": sorted(os.sched_getaffinity(front.pid)),
                    }))
                    if report is not None:
                        report.update(device_port=port, host_port=30002, ready=True)
                        args = module("bench.scale", "--model", model, "--out", str(OUT / "pilot"))
                        if output_tokens == "scale-smoke":
                            args.append("--smoke")
                        report["client_exit"] = subprocess.run(args, timeout=300).returncode
                        require(front.poll() is None, "frontend exited during pilot")
                    else:
                        pilot = measure(model, True, output_tokens)
                        rate = pilot["phases"]["ab"]["effects"]["requests_per_s"]["median_ratio"]
                        if rate > 1.05 and pilot["gates"]["aa_every_pair_within_20_percent"]:
                            measure(model, False, output_tokens)
                        else:
                            print("Pilot did not qualify for confirmation", flush=True)
                    inventory("end")
            if report is not None:
                reactor.TIMEOUT = 10
                report["final_metrics"] = reactor.request_json(30002, "GET", "/metrics")
            drain = reactor.request_json(30002, "POST", "/drain", status=202)
        if report is not None:
            report.update(drain=drain, host_exit=host.returncode)


def main(model, output_tokens):
    OUT.mkdir(exist_ok=True)
    if output_tokens not in SCALE:
        return benchmark(model, output_tokens, None)
    report = dict(mode=output_tokens, ready=False, device_validated=False, validated=False)
    try:
        benchmark(model, output_tokens, report)
        pilot = OUT / "pilot"
        if report["client_exit"] and not (pilot / "workload.jsonl").exists():
            report["error"] = "workload setup failed, see pilot/summary.json or client output"
            return report["client_exit"]
        validate_device(report, (OUT / "executor.log").read_text(errors="replace"), pilot)
        report["device_validated"] = True
        report["validated"] = report["client_exit"] == 0
        return report["client_exit"]
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(OUT / "executor.json", report)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
