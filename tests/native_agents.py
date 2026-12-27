"""Launch one GPU worker at a time with the Rattle token host and Rust frontend."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from tests import reactor
from tests.native_frontend import process
from tests.native_qwen import MODEL, ready
from tests.reactor_worker import child


def run(args, spec):
    worker = "serving.spec_device" if spec else "serving.compute_worker"
    mode = "--serve-spec" if spec else "--serve"
    reactor.TIMEOUT = 420
    with child(sys.executable, "-B", "-m", worker, "--model", str(args.model)) as device:
        device_port = reactor.listen_port(device.stdout, b"DEVICE")
        with child(args.binary.resolve(), mode, "0", str(device_port)) as host:
            host_port = reactor.listen_port(host.stdout)
            reactor.TIMEOUT = 20
            with socket.socket() as reservation:
                reservation.bind((reactor.HOST, 0))
                port = reservation.getsockname()[1]
            with process(args.frontend.resolve(), str(host_port), str(port),
                         MODEL, args.model, "--qwen3-tools") as frontend:
                ready(port, frontend)
                env = dict(os.environ)
                if args.sdk:
                    env["PYTHONPATH"] = args.sdk
                subprocess.run(
                    [sys.executable, "-Bu", "-m", "tests.agent_client", "--port", str(port),
                     "--host-port", str(host_port), "--model", MODEL, "--mode", "both",
                     *(["--native-spec"] if spec else [])],
                    env=env, timeout=330, check=True,
                )
                if frontend.poll() is not None:
                    raise RuntimeError(f"frontend exited early: {frontend.returncode}")
            final = reactor.wait_metrics(host_port, **reactor.IDLE, terminals=4, cancelled=0, stale=0)
            print(json.dumps({"host": mode, "final": final}), file=sys.stderr, flush=True)
            reactor.request_json(host_port, "POST", "/drain", status=202)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--frontend", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--native", choices=("base", "spec", "both"), default="base")
    parser.add_argument("--sdk", help="optional PYTHONPATH only for the isolated SDK client")
    args = parser.parse_args()
    if args.native in ("base", "both"):
        run(args, False)
    if args.native in ("spec", "both"):
        run(args, True)
