"""Same-host, single-L4 launch for warm HTTP completions."""
import json
import os
from pathlib import Path
import subprocess
import sys

from bench.run import BASE, OUT, inventory, module, server
from tests import reactor
from tests.native_frontend import process
from tests.native_qwen import ready
from tests.reactor_worker import child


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


def baseline(model):
    return module("sglang.launch_server", "--model-path", model, "--served-model-name", Path(model).name,
                  "--host", "127.0.0.1", "--port", "30000", "--tp", "1",
                  "--dtype", "bfloat16", "--mem-fraction-static", "0.35",
                  "--cuda-graph-max-bs", "8", "--max-running-requests", "8",
                  "--max-total-tokens", "4096", "--page-size", "16", "--chunked-prefill-size", "128",
                  "--context-length", "1152", "--attention-backend", "flashinfer", "--enable-cache-report")


def main(model, output_tokens):
    OUT.mkdir(exist_ok=True)
    inventory("start")
    subprocess.run(module("unittest", "tests.native_bench"), check=True)
    base = baseline(model)
    reactor.TIMEOUT = 500
    with child(*module("serving.compute_worker", "--model", model)) as worker:
        port = reactor.listen_port(worker.stdout, b"DEVICE")
        with child("./sgl", "--serve", "30002", str(port)) as host:
            assert reactor.listen_port(host.stdout) == 30002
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
                    pilot = measure(model, True, output_tokens)
                    rate = pilot["phases"]["ab"]["effects"]["requests_per_s"]["median_ratio"]
                    if rate > 1.05 and pilot["gates"]["aa_every_pair_within_20_percent"]:
                        measure(model, False, output_tokens)
                    else:
                        print("Pilot did not qualify for confirmation", flush=True)
                    inventory("end")
            reactor.request_json(30002, "POST", "/drain", status=202)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
