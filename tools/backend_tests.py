"""Private CPU integration checks against released Dynamo components."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import modal

app = modal.App("rattle-sgl-dynamo", include_source=False)
base = modal.Image.debian_slim(python_version="3.12").pip_install(
    "ai-dynamo-runtime==1.8.0", "pyzmq==27.1.0", "msgpack==1.1.2", "aiohttp==3.12.15",
)
full = base.pip_install("ai-dynamo==1.8.0")


def run(files, mode, *flags):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name, data in files.items():
            f = root / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        (root / "sgl").chmod(0o700)
        return subprocess.run(
            [sys.executable, "-m", "tests." + mode, "--binary", "./sgl", *flags],
            cwd=root, timeout=330,
        ).returncode


@app.function(image=base.add_local_file(__file__, "/root/backend_tests.py"), cpu=(1, 3),
              memory=(2048, 4096), timeout=360, retries=0, max_containers=1)
def indexer(files):
    return run(files, "kv_events")


@app.function(image=full.add_local_file(__file__, "/root/backend_tests.py"), cpu=(2, 4),
              memory=(4096, 8192), timeout=360, retries=0, max_containers=1)
def sidecar(files, with_events):
    return run(files, "dynamo_sidecar", *(["--kv-events"] if with_events else []))


@app.local_entrypoint()
def main(binary: str, out: str, mode: str = "kv_events", with_events: bool = False):
    target = {"kv_events": indexer, "dynamo_sidecar": sidecar}[mode]
    root = Path(__file__).resolve().parents[1]
    names = {"serving/__init__.py", "serving/http_server.py", "serving/driver.py",
             "serving/kv_events.py", "serving/token_api.py", "protocols/route/index.py",
             "tests/__init__.py", "tests/http_smoke.py", f"tests/{mode}.py", f"serving/{mode}.py"}
    files = {name: (root / name).read_bytes() for name in sorted(names)}
    files["sgl"] = Path(binary).read_bytes()
    if not files["sgl"] or files["sgl"] != Path(binary + ".verdict").read_bytes():
        raise ValueError("scheduler verdict mismatch")
    folder = Path(out)
    folder.mkdir(exist_ok=False, parents=True)
    manifest = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    manifest["tools/backend_tests.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (folder / "inputs.json").write_text(json.dumps(manifest, indent=2))
    code = target.remote(files, with_events) if mode == "dynamo_sidecar" else target.remote(files)
    (folder / "receipt.json").write_text(json.dumps(dict(mode=mode, with_events=with_events, exit_code=code)))
    if code:
        raise SystemExit(code)
