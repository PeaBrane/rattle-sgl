"""Run the loopback Agents SDK smoke test on a short-lived Modal L4."""

import hashlib
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

import modal


MODEL = "Qwen/Qwen3-0.6B"
SERVED_MODEL = "Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SDK = ("openai-agents==0.30.0", "openai==3.69.1", "httpx2==2.12.0")
FILES = (
    "serving/__init__.py", "serving/http_server.py", "serving/chat.py", "serving/tool_calls.py",
    "serving/driver.py", "serving/qwen.py", "tests/__init__.py", "tests/agent_client.py",
)
SPEC_FILES = (
    "serving/serialized.py", "serving/spec_backend.py", "serving/speculative.py",
    "protocols/spec/adapter.py",
)
NATIVE_FILES = (
    "serving/__init__.py", "serving/driver.py", "serving/qwen.py", "serving/compute_worker.py",
    "tests/__init__.py", "tests/reactor.py", "tests/reactor_worker.py", "tests/native_frontend.py",
    "tests/native_qwen.py",
)
PORT = 8000
app = modal.App("rattle-sgl-agent-test", include_source=False)
image = (
    modal.Image.from_registry("lmsysorg/sglang:v0.5.6.post2")
    .entrypoint([])
    .env({"HF_HUB_DISABLE_XET": "1", "MAX_JOBS": "4", "OMP_NUM_THREADS": "1"})
    .run_commands("python -m pip install --target /opt/sdk " + " ".join(SDK))
)


def wait_ready(server):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"chat server exited before readiness with status {server.returncode}")
        connection = HTTPConnection("127.0.0.1", PORT, timeout=2)
        try:
            connection.request("GET", "/health")
            response = connection.getresponse()
            if response.status == 200 and json.loads(response.read()) == {"status": "ok"}:
                return
        except (OSError, HTTPException):
            pass
        finally:
            connection.close()
        time.sleep(0.25)
    raise TimeoutError("chat server did not report ready within 300 seconds")


def run_chat(root, results, model, spec):
    command = [
        sys.executable, "-u", "-m", "serving.http_server", "--chat", "--model", model,
        "--served-model-name", SERVED_MODEL, "--binary", "./sgl", "--port", str(PORT),
    ]
    if spec:
        command.extend(["--execution", "spec", "--controller", "./spec", "--batch-size", "1"])
    with (results / "server.log").open("wb") as server_log, subprocess.Popen(
        command, cwd=root, stdout=server_log, stderr=subprocess.STDOUT,
    ) as server:
        try:
            wait_ready(server)
            with (results / "client.jsonl").open("wb") as output, (results / "client.log").open("wb") as log:
                client = subprocess.run(
                    [sys.executable, "-u", "-m", "tests.agent_client", "--port", str(PORT),
                     "--model", SERVED_MODEL, "--mode", "both"],
                    cwd=root, env={**os.environ, "PYTHONPATH": "/opt/sdk"},
                    stdout=output, stderr=log, timeout=330,
                )
            if client.returncode:
                return client.returncode
            evidence = [json.loads(line) for line in (results / "client.jsonl").read_text().splitlines()]
            if [(item["model"], item["mode"]) for item in evidence] != [
                (SERVED_MODEL, "json"), (SERVED_MODEL, "stream"),
            ]:
                raise RuntimeError("expected JSON and streamed evidence for the real model")
            if server.poll() is not None:
                raise RuntimeError(f"chat server exited with status {server.returncode}")
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)
    if server.returncode != 0:
        raise RuntimeError(f"chat server shutdown failed with status {server.returncode}")
    return 0


def run_native(root, results, model, mode):
    with (results / "client.jsonl").open("wb") as output, (results / "server.log").open("wb") as log:
        proc = subprocess.run(
            [sys.executable, "-Bu", "-m", "tests.native_agents", "--binary", "./sgl",
             "--frontend", "./front", "--native", mode, "--model", model, "--sdk", "/opt/sdk"],
            cwd=root, stdout=output, stderr=log, timeout=620,
        )
    if proc.returncode:
        return proc.returncode
    evidence = [json.loads(line) for line in (results / "client.jsonl").read_text().splitlines()]
    hosts = {"base": ["--serve"], "spec": ["--serve-spec"], "both": ["--serve", "--serve-spec"]}
    expected = [(host, SERVED_MODEL, transport) for host in hosts[mode] for transport in ("json", "stream")]
    if [(item["host"], item["model"], item["mode"]) for item in evidence] != expected:
        raise RuntimeError("incomplete native SDK evidence")
    return 0


@app.function(image=image.add_local_file(__file__, "/root/agent_test.py"), gpu="L4", cpu=(2, 8),
              memory=(8192, 32768), timeout=720, retries=0, max_containers=1)
def gpu(files, native=""):
    from huggingface_hub import snapshot_download

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        results = root / "results"
        results.mkdir()
        for name, data in files.items():
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        for name in ("sgl", "spec", "front"):
            if name in files:
                (root / name).chmod(0o700)
        try:
            with (results / "devices.csv").open("wb") as output:
                subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                "--format=csv"], stdout=output, stderr=subprocess.STDOUT,
                               check=True, timeout=10)
            model = snapshot_download(
                MODEL, revision=REVISION, allow_patterns=["*.json", "model.safetensors", "merges.txt"],
                local_dir=str(root / SERVED_MODEL),
            )
            if native:
                code = run_native(root, results, model, native)
            else:
                code = run_chat(root, results, model, "spec" in files)
        except Exception:
            (results / "failure.txt").write_text(traceback.format_exc())
            code = 1
        return code, {path.name: path.read_bytes() for path in results.iterdir()}


def checked(binary):
    verdict = binary.with_name(binary.name + ".verdict")
    data = binary.read_bytes()
    if not data or data != verdict.read_bytes():
        raise ValueError(f"verdict mismatch for {binary.name}")
    return data


@app.local_entrypoint()
def main(binary: str, out: str, spec: str = "", native: str = "", frontend: str = "", source: str = ""):
    root = Path(__file__).resolve().parents[1]
    if native:
        if native not in ("base", "spec", "both") or not frontend or spec:
            raise ValueError("native requires base/spec/both, --frontend and no Python --spec controller")
        names = NATIVE_FILES + (("serving/spec_device.py",) if native != "base" else ())
        files = {name: ((Path(source) if source else root) / name).read_bytes() for name in names}
        for name in ("tests/native_agents.py", "tests/native_wire.py", "tests/agent_client.py"):
            files[name] = (root / name).read_bytes()
        front = Path(frontend)
        receipt = json.loads(front.with_name("receipt.json").read_bytes())
        files["front"] = front.read_bytes()
        if not receipt["compatible"] or receipt["sha256"] != hashlib.sha256(files["front"]).hexdigest():
            raise ValueError("incompatible or mismatched Rust frontend")
    else:
        if frontend or source:
            raise ValueError("--frontend and --source require --native")
        names = FILES + SPEC_FILES if spec else FILES
        files = {name: (root / name).read_bytes() for name in names}
    files["sgl"] = checked(Path(binary))
    if spec:
        files["spec"] = checked(Path(spec))

    output = Path(out)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    manifest["tools/agent_test.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name in ("sgl", "spec"):
        if name in files:
            manifest[f"{name}.verdict"] = manifest[name]
    (output / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")

    start = time.monotonic()
    code = 1
    try:
        code, evidence = gpu.remote(files, native)
        for name, data in evidence.items():
            (output / name).write_bytes(data)
    finally:
        receipt = {
            "mode": f"native-{native}" if native else ("spec" if spec else "base"),
            "model": MODEL, "revision": REVISION,
            "sdk": SDK, "exit_code": code, "seconds": time.monotonic() - start,
        }
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(receipt, flush=True)
    if code:
        raise SystemExit(code if code > 0 else 128 - code)
