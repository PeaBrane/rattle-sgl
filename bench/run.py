"""Isolated single-host pilot or confirmation against a stock SGLang server."""

import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import contextmanager
from urllib.error import URLError
from urllib.request import urlopen


OUT = Path("results")
BASE = "http://127.0.0.1:30000"
CANDIDATE = "http://127.0.0.1:30001"


def module(name, *args):
    return [sys.executable, "-u", "-m", name, *args]


@contextmanager
def server(name, command, url):
    (OUT / f"{name}.json").write_text(json.dumps(command))
    with (OUT / f"{name}.log").open("wb") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 390
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(url + "/health", timeout=3) as reply:
                        if reply.status == 200:
                            break
                except (URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError(f"{name} failed readiness, exit={proc.poll()}")
            print(name, "ready", flush=True)
            yield proc
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited during comparison")
        except BaseException:
            print((OUT / f"{name}.log").read_text(errors="replace")[-2800:], flush=True)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def inventory(tag):
    with (OUT / f"gpu-{tag}.txt").open("w") as log:
        subprocess.run(["nvidia-smi", "-q"], stdout=log, check=True)
    data = {key: importlib.metadata.version(key) for key in
            ("sglang", "flashinfer-python", "torch", "transformers", "aiohttp")}
    data.update(python=sys.version, affinity=sorted(os.sched_getaffinity(0)))
    print(data, flush=True)
    (OUT / "versions.json").write_text(json.dumps(data))
    if data["sglang"] != "0.5.6.post2":
        raise RuntimeError("unexpected SGLang version")


def main(model, mode):
    OUT.mkdir(exist_ok=True)
    inventory("start")
    if mode in ("radix", "radix-confirm", "radix-text"):
        args = ["--confirm"] if mode == "radix-confirm" else []
        if mode == "radix-text":
            args.append("--compare-text")
        return subprocess.call(module("bench.radix", "--binary", "./sgl",
                                      "--out", str(OUT / "radix"), *args))
    if mode not in ("smoke", "confirm", "http"):
        raise ValueError("unknown run mode")
    name = Path(model).name
    candidate = module("serving.http_server", "--binary", "./sgl", "--model", model,
                       "--port", "30001", "--num-pages", "512", "--page-size", "16",
                       "--batch-size", "8", "--chunk-size", "512", "--ignore-eos")
    base = module("sglang.launch_server", "--model-path", model, "--served-model-name", name,
                  "--host", "127.0.0.1", "--port", "30000", "--tp", "1",
                  "--dtype", "bfloat16", "--mem-fraction-static", "0.35",
                  "--cuda-graph-max-bs", "8", "--max-running-requests", "8",
                  "--max-total-tokens", "8192", "--page-size", "16",
                  "--context-length", "4096", "--stream-interval", "1",
                  "--attention-backend", "flashinfer")
    with server("candidate", candidate, CANDIDATE):
        test = subprocess.run(module("tests.gpu_http", CANDIDATE, model),
                              stdout=subprocess.PIPE, text=True, timeout=360)
        print(test.stdout, flush=True)
        (OUT / "gpu-http.json").write_text(test.stdout)
        test.check_returncode()
        if mode == "http":
            return 0
        with server("baseline", base, BASE):
            inventory("ready")
            schedules = [("stream", ["--seed", "43"] if mode == "confirm" else [])]
            if mode == "confirm":
                schedules.append(("streamShort", [
                    "--seed", "44", "--prompt-tokens", "256", "--output-tokens", "8",
                ]))
            result = 0
            for label, args in schedules:
                trial = subprocess.call(module(
                    "bench.compare", "--base", BASE, "--candidate", CANDIDATE, "--model", model,
                    "--mode", mode, "--out", str(OUT / label), "--timeout-s", "90", *args))
                result = result or trial
                if trial:
                    summary = OUT / label / "summary.json"
                    if not summary.exists() or json.loads(summary.read_text())["failures"]:
                        break
            with urlopen(CANDIDATE + "/metrics", timeout=5) as response:
                (OUT / "candidate-metrics.json").write_bytes(response.read())
            inventory("end")
            return result


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
