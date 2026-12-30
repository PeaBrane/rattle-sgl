"""Run the Rust frontend and checked host with the Agents SDK on a Modal L4."""

import hashlib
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
    "tests/fixtures/__init__.py", "tests/fixtures/driver.py", "tests/executor.py",
    "tests/__init__.py", "tests/reactor.py", "tests/reactor_worker.py", "tests/native_frontend.py",
    "tests/native_qwen.py",
)
app = modal.App("rattle-sgl-agent-test", include_source=False)
image = (
    modal.Image.from_registry("lmsysorg/sglang:v0.5.6.post2")
    .entrypoint([])
    .env({"HF_HUB_DISABLE_XET": "1", "MAX_JOBS": "4", "OMP_NUM_THREADS": "1"})
    .run_commands("python -m pip install --target /opt/sdk " + " ".join(SDK))
)


def run_native(root, results, model, mode):
    with (results / "client.jsonl").open("wb") as output, (results / "server.log").open("wb") as log:
        proc = subprocess.run(
            [sys.executable, "-Bu", "-m", "tests.native_agents", "--binary", "./sgl",
             "--frontend", "./front", "--native", mode, "--model", model, "--sdk", "/opt/sdk"],
            cwd=root, env=dict(os.environ, SGL_EXECUTOR=str(root / "executor")),
            stdout=output, stderr=log, timeout=620,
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
def gpu(files, native):
    from huggingface_hub import snapshot_download

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        results = root / "results"
        results.mkdir()
        for name, data in files.items():
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        for name in ("sgl", "front", "executor"):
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
            code = run_native(root, results, model, native)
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
def main(binary: str, frontend: str, out: str, native: str = "base", source: str = "",
         executor: str = ""):
    # Only the local entry point can import from the checkout before staging.
    from tests.executor import executor_path

    root = Path(__file__).resolve().parents[1]
    if native not in ("base", "spec", "both"):
        raise ValueError("--native must be base, spec or both")
    source_root = Path(source) if source else root
    files = {name: (source_root / name).read_bytes() for name in FILES}
    for name in ("tests/native_agents.py", "tests/native_wire.py", "tests/agent_client.py"):
        files[name] = (root / name).read_bytes()
    front = Path(frontend)
    receipt = json.loads(front.with_name("receipt.json").read_bytes())
    files["front"] = front.read_bytes()
    if not receipt["compatible"] or receipt["sha256"] != hashlib.sha256(files["front"]).hexdigest():
        raise ValueError("incompatible or mismatched Rust frontend")
    files["sgl"] = checked(Path(binary))
    files["executor"] = executor_path(executor).read_bytes()

    output = Path(out)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    manifest["tools/agent_test.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest["sgl.verdict"] = manifest["sgl"]
    (output / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")

    start = time.monotonic()
    code = 1
    try:
        code, evidence = gpu.remote(files, native)
        for name, data in evidence.items():
            (output / name).write_bytes(data)
    finally:
        receipt = {
            "mode": f"native-{native}",
            "model": MODEL, "revision": REVISION,
            "sdk": SDK, "exit_code": code, "seconds": time.monotonic() - start,
        }
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(receipt, flush=True)
    if code:
        raise SystemExit(code if code > 0 else 128 - code)
