"""Use a real Qwen3 worker with Dynamo's released frontend on one private L4."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import modal

app = modal.App("rattle-sgl-dynamo-gpu", include_source=False)
image = (
    modal.Image.from_registry("lmsysorg/sglang:v0.5.6.post2").entrypoint([])
    .env({"HF_HUB_DISABLE_XET": "1", "MAX_JOBS": "4", "OMP_NUM_THREADS": "1"})
    .run_commands("python -m pip install --target /opt/sidecar ai-dynamo==1.8.0 msgpack==1.1.2 pyzmq==27.1.0")
    .pip_install("msgpack==1.1.2", "pyzmq==27.1.0")
)
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


@app.function(image=image.add_local_file(__file__, "/root/dynamo_gpu.py"), gpu="L4",
              cpu=(4, 8), memory=(16384, 32768), timeout=720, retries=0, max_containers=1)
def smoke(files):
    from huggingface_hub import snapshot_download

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name, data in files.items():
            f = root / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        (root / "sgl").chmod(0o700)
        model = snapshot_download("Qwen/Qwen3-0.6B", revision=REVISION,
                                  allow_patterns=["*.json", "model.safetensors", "merges.txt"],
                                  local_dir=str(root / "Qwen3-0.6B"))
        test = subprocess.run(
            [sys.executable, "-m", "tests.dynamo_sidecar", "--binary", "./sgl",
             "--model", model, "--kv-events"],
            cwd=root, env={**os.environ, "PYTHONPATH": "/opt/sidecar"},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=630,
        )
        return test.returncode, test.stdout


@app.local_entrypoint()
def main(binary: str, out: str):
    root = Path(__file__).resolve().parents[1]
    names = ["serving/__init__.py", "serving/http_server.py", "serving/driver.py",
             "serving/kv_events.py", "serving/token_api.py", "protocols/route/index.py",
             "tests/__init__.py", "tests/dynamo_sidecar.py", "serving/dynamo_sidecar.py",
             "serving/qwen.py"]
    files = {name: (root / name).read_bytes() for name in names}
    files["sgl"] = Path(binary).read_bytes()
    if not files["sgl"] or files["sgl"] != Path(binary + ".verdict").read_bytes():
        raise ValueError("scheduler verdict mismatch")
    folder = Path(out)
    folder.mkdir(exist_ok=False, parents=True)
    manifest = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    manifest["tools/dynamo_gpu.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (folder / "inputs.json").write_text(json.dumps(manifest, indent=2))
    code, log = smoke.remote(files)
    (folder / "run.log").write_bytes(log)
    print(log.decode(errors="replace")[-1400:])
    (folder / "receipt.json").write_text(json.dumps(dict(revision=REVISION, exit_code=code)))
    if code:
        raise SystemExit(code)
