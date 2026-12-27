"""Radix benchmark entry point and launch helpers for native comparisons."""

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


def main(_model, mode):
    options = {"radix": (), "radix-confirm": ("--confirm",), "radix-text": ("--compare-text",)}
    if mode not in options:
        raise ValueError(f"unknown radix mode: {mode}")
    OUT.mkdir(exist_ok=True)
    inventory("start")
    return subprocess.call(module("bench.radix", "--binary", "./sgl",
                                  "--out", str(OUT / "radix"), *options[mode]))


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
