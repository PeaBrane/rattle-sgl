"""Exercise Dynamo's released frontend with a checked Qwen3 worker on private L4s."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

import modal

app = modal.App("rattle-sgl-dynamo-gpu", include_source=False)
image = (
    modal.Image.from_registry("lmsysorg/sglang:v0.5.6.post2").entrypoint([])
    .env({"HF_HUB_DISABLE_XET": "1", "MAX_JOBS": "4", "OMP_NUM_THREADS": "1"})
    .run_commands("python -m pip install --target /opt/sidecar ai-dynamo==1.8.0 msgpack==1.1.2 pyzmq==27.1.0")
    .pip_install("msgpack==1.1.2", "pyzmq==27.1.0")
)
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
FILES = (
    "serving/__init__.py", "serving/http_server.py", "serving/driver.py",
    "serving/kv_events.py", "serving/token_api.py", "protocols/route/index.py",
    "tests/__init__.py", "tests/dynamo_sidecar.py", "serving/dynamo_sidecar.py",
    "serving/qwen.py",
)
SERIAL_FILES = {
    "pd": ("serving/disagg.py", "protocols/pd/client.py"),
    "hicache": ("serving/hicache.py", "serving/tier_backend.py", "protocols/hicache/adapter.py"),
    "spec": ("serving/spec_backend.py", "serving/speculative.py", "protocols/spec/adapter.py"),
}


def run_smoke(files, execution):
    from huggingface_hub import snapshot_download

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name, data in files.items():
            f = root / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        (root / "sgl").chmod(0o700)
        serial = execution != "batch"
        if serial:
            (root / execution).chmod(0o700)
        devices = root / "devices.csv"
        run_log = root / "run.log"
        with run_log.open("w") as log:
            try:
                with devices.open("wb") as inventory:
                    subprocess.run(
                        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                        stdout=inventory, stderr=subprocess.STDOUT, check=True, timeout=10,
                    )
                model = snapshot_download(
                    "Qwen/Qwen3-0.6B", revision=REVISION,
                    allow_patterns=["*.json", "model.safetensors", "merges.txt"],
                    local_dir=str(root / "Qwen3-0.6B"),
                )
                command = [sys.executable, "-m", "tests.dynamo_sidecar", "--binary", "./sgl",
                           "--model", model, "--kv-events"]
                if serial:
                    command.extend(["--execution", execution, "--controller", f"./{execution}"])
                code = subprocess.run(
                    command, cwd=root, env={**os.environ, "PYTHONPATH": "/opt/sidecar"},
                    stdout=log, stderr=subprocess.STDOUT, timeout=630,
                ).returncode
            except Exception:
                traceback.print_exc(file=log)
                code = 1
        return code, {path.name: path.read_bytes() for path in (devices, run_log)}


gpu_image = image.add_local_file(__file__, "/root/dynamo_gpu.py")


@app.function(image=gpu_image, gpu="L4",
              cpu=(4, 8), memory=(16384, 32768), timeout=720, retries=0, max_containers=1)
def smoke(files, execution):
    return run_smoke(files, execution)


@app.function(image=gpu_image, gpu="L4:2",
              cpu=(4, 8), memory=(16384, 32768), timeout=720, retries=0, max_containers=1)
def smoke_pd(files):
    return run_smoke(files, "pd")


def checked(path, label):
    binary = Path(path)
    data = binary.read_bytes()
    if not data or data != binary.with_name(binary.name + ".verdict").read_bytes():
        raise ValueError(f"{label} verdict mismatch")
    return data


@app.local_entrypoint()
def main(binary: str, out: str, execution: str = "batch", controller: str = ""):
    if execution != "batch" and execution not in SERIAL_FILES:
        raise ValueError("--execution must be batch, pd, hicache or spec")
    if execution == "batch" and controller:
        raise ValueError("--controller requires pd, hicache or spec")
    if execution != "batch" and not controller:
        raise ValueError(f"--execution {execution} requires --controller")

    root = Path(__file__).resolve().parents[1]
    names = FILES
    if controller:
        names += ("serving/serialized.py", *SERIAL_FILES[execution])
    files = {name: (root / name).read_bytes() for name in names}
    files["sgl"] = checked(binary, "scheduler")
    if controller:
        files[execution] = checked(controller, f"{execution} controller")

    folder = Path(out)
    folder.mkdir(exist_ok=False, parents=True)
    manifest = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    manifest["tools/dynamo_gpu.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest["sgl.verdict"] = manifest["sgl"]
    if controller:
        manifest[f"{execution}.verdict"] = manifest[execution]
    (folder / "inputs.json").write_text(json.dumps(manifest, indent=2))
    code = 1
    try:
        if execution == "pd":
            code, evidence = smoke_pd.remote(files)
        else:
            code, evidence = smoke.remote(files, execution)
        for name, data in evidence.items():
            (folder / name).write_bytes(data)
        print(evidence["run.log"].decode(errors="replace")[-1400:])
    finally:
        receipt = dict(mode=execution, revision=REVISION, exit_code=code)
        (folder / "receipt.json").write_text(json.dumps(receipt))
    if code:
        raise SystemExit(code)
