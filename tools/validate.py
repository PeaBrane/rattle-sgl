"""Send just project sources and the checked executable to a short-lived Modal app."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import modal

app = modal.App("rattle-sgl-validate", include_source=False)
cpu_image = modal.Image.debian_slim(python_version="3.13").pip_install("aiohttp==3.12.15")
gpu_image = modal.Image.from_registry(
    "lmsysorg/sglang:v0.5.6.post2"
).entrypoint([]).env({"HF_HUB_DISABLE_XET": "1", "MAX_JOBS": "4", "OMP_NUM_THREADS": "1"})
MODEL = "c1899de289a04d12100db370d81485cdf75e47ca"
BLOCKS = {
    "mla": ("mla", "mla"),
    "mla-projected": ("mla", "mla_projected"),
    "gqa": ("gqa", "gqa"),
    "fp8": ("fp8", "fp8"),
}
PROTOCOLS = {
    "pd": ("disagg", "disagg"),
    "hicache": ("hicache", "hicache"),
    "spec": ("speculative", "speculative"),
    "route": ("router", "routing"),
    "ranks": ("ranks", "ranks"),
}


@app.function(image=cpu_image, cpu=(1, 3), memory=(2048, 4096), timeout=420, retries=0,
              max_containers=1, serialized=True)
def cpu(files, seeds):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for name, data in files.items():
            f = root / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        (root / "sgl").chmod(0o700)
        checks = [("tests.adversarial", ["--binary", "./sgl", "--seeds", str(seeds), "--fork-matrix"]),
                  ("tests.http_smoke", ["--binary", "./sgl"]), ("tests.tool_calls", []),
                  ("tests.chat", ["--binary", "./sgl"]),
                  ("unittest", ["tests.kv_observation", "tests.test_compute_worker", "tests.cancel_fence"]),
                  ("tests.reactor", ["--binary", "./sgl"]),
                  ("tests.reactor_worker", ["--binary", "./sgl"]),
                  ("tests.tier_reactor", ["--binary", "./sgl"]),
                  ("tests.tier_pressure", ["--binary", "./sgl"]),
                  ("tests.tier_qwen", ["--binary", "./sgl", "--model", "mock", "--out", "tier.json",
                                       "--deadline", "135"]),
                  ("tests.pd_reactor", ["--binary", "./sgl"]),
                  ("tests.pd_qwen", ["--binary", "./sgl", "--model", "mock", "--out", "pd.json",
                                     "--deadline", "135"])]
        if "route" in files:
            (root / "route").chmod(0o700)
            checks = [("protocols.route.test_index", ["./route"]), ("tests.routing", ["./sgl", "./route"])]
        if "spec" in files:
            (root / "spec").chmod(0o700)
            checks.append(("tests.spec_batch", ["./sgl", "./spec"]))
        for name, args in checks:
            result = subprocess.run([sys.executable, "-m", name, *args], cwd=d, timeout=180)
            if result.returncode:
                return result.returncode
        return 0


@app.function(image=gpu_image.add_local_file(__file__, "/root/validate.py"), gpu="L4", cpu=(2, 8), memory=(8192, 32768), timeout=1200,
              retries=0, max_containers=1)
def gpu(files, mode):
    from huggingface_hub import snapshot_download

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for name, data in files.items():
            f = root / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        (root / "sgl").chmod(0o700)
        subprocess.run(["nvidia-smi"], check=True)
        results = root / "results"
        results.mkdir()
        if (root / "measure_guard.sh").exists():
            subprocess.run(["bash", "measure_guard.sh"], cwd=d, check=True)
            with (results / "host.txt").open("w") as log:
                subprocess.run(["bash", "host_preflight.sh"], cwd=d, stdout=log, check=True)
        model = "-"
        if mode not in BLOCKS and not mode.startswith("radix"):
            model = snapshot_download("Qwen/Qwen3-0.6B", revision=MODEL,
                                      allow_patterns=["*.json", "model.safetensors", "merges.txt"],
                                      local_dir=str(root / "Qwen3-0.6B"))
        cmd = ["tests.gpu_correctness", model] if mode == "gpu" else ["bench.run", model, mode]
        if mode in {"native", "native-eight", "native-tickets", "resources"}:
            (root / "front").chmod(0o700)
            cmd = ["bench.native_run", model, {"native-eight": "8", "native-tickets": "tickets"}.get(mode, "1")]
            if mode == "resources":
                cmd = ["bench.resource_run", model]
        if mode == "reactor":
            cmd = ["tests.reactor_worker", "--model", model, "--binary", "./sgl"]
        if mode == "tier-native":
            cmd = ["tests.tier_qwen", "--binary", "./sgl", "--model", model,
                   "--out", "results/tier.json", "--deadline", "510"]
        if mode in BLOCKS:
            _, test = BLOCKS[mode]
            cmd = ["tests." + test, "--binary", "./sgl", "--out", f"results/{test}.json"]
        if mode == "tier":
            for binary in ("route", "hicache"):
                (root / binary).chmod(0o700)
            cmd = ["tests.tier_routing", model, "./sgl", "./hicache", "./route"]
        if mode in {"spec", "hicache"}:
            (root / mode).chmod(0o700)
            cmd = ["tests." + PROTOCOLS[mode][1], model, "./sgl", "./" + mode]
        code = subprocess.run([sys.executable, "-m", *cmd], cwd=d, timeout=1100).returncode
        if not code and mode in {"spec", "hicache"}:
            code = worker_test(root, model, mode)
        return code, {str(f.relative_to(results)): f.read_bytes()
                      for f in results.rglob("*") if f.is_file()}


@app.function(image=gpu_image.add_local_file(__file__, "/root/validate.py"), gpu="L4:2",
              cpu=(4, 8), memory=(16384, 24576), timeout=600, retries=0, max_containers=1)
def hybrid(files, mode):
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for name, data in files.items():
            f = root / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        (root / "sgl").chmod(0o700)
        results = root / "results"
        results.mkdir()
        with (results / "devices.txt").open("w") as output:
            subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                            "--format=csv"], check=True, stdout=output)
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nproc-per-node=2", "-m", "tests.hybrid_lab", "./sgl"]
        if mode in {"pd", "split"}:
            from huggingface_hub import snapshot_download

            model = snapshot_download("Qwen/Qwen3-0.6B", revision=MODEL,
                                      allow_patterns=["*.json", "model.safetensors", "merges.txt"],
                                      local_dir=str(root / "Qwen3-0.6B"))
            if mode == "split":
                budget = max(1, int(510 - (time.monotonic() - started)))
                command = [sys.executable, "-m", "tests.pd_qwen", "--binary", "./sgl",
                           "--model", model, "--out", "results/pd.json", "--deadline", str(budget)]
            else:
                (root / "pd").chmod(0o700)
                command = [sys.executable, "-m", "tests.disagg", model, "./sgl", "./pd"]
        elif mode in {"ranks", "moe", "ep"}:
            (root / "ranks").chmod(0o700)
            test = {"moe": "tests.moe_lab", "ep": "tests.ep_lab"}.get(mode, "tests.ranks")
            command[-2:] = [test, "./sgl", "./ranks"]
        try:
            code = subprocess.run(command, cwd=d, timeout=budget + 40 if mode == "split" else 555).returncode
        except subprocess.TimeoutExpired:
            if mode != "split":
                raise
            code = 124
            (results / "timeout.txt").write_text("split test exceeded its cleanup deadline\n")
        if not code and mode == "pd":
            code = worker_test(root, model, mode)
        return code, {str(f.relative_to(results)): f.read_bytes()
                      for f in results.rglob("*") if f.is_file()}


def worker_test(root, model, mode):
    return subprocess.run([sys.executable, "-m", "tests.worker_modes", model, "./sgl", mode,
                           "./" + mode], cwd=root, timeout=430).returncode


def checked(binary):
    data = binary.read_bytes()
    if not data or data != binary.with_name(binary.name + ".verdict").read_bytes():
        raise ValueError(f"verdict mismatch for {binary.name}")
    return data


def check_moe(folder):
    reports = [json.loads((folder / f"moe-{r}.json").read_text()) for r in range(2)]
    for rank, report in enumerate(reports):
        if not report["passed"] or report["rank"] != rank or not report["cases"]:
            raise ValueError(f"invalid rank {rank} receipt")
        expected = [(case, decision) for case in report["cases"]
                    for decision in ["abort"] + ["commit"] * 5]
        if [(p["case"], p["decision"]) for p in report["plans"]] != expected:
            raise ValueError(f"incomplete rank {rank} run")
    a, b = reports
    if a["cases"] != b["cases"] or a["seed"] != b["seed"]:
        raise ValueError("different MoE inputs")
    for left, right in zip(a["plans"], b["plans"], strict=True):
        for key in ("case", "shape", "start", "plan", "decision", "events", "payload", "rows"):
            if left[key] != right[key]:
                raise ValueError(f"ranks disagree on {key} in {left['case']}")


@app.local_entrypoint()
def main(binary: str, mode: str = "cpu", seeds: int = 4, out: str = "", guards: str = "",
         controller: str = "", index: str = "", frontend: str = ""):
    root = Path(__file__).resolve().parents[1]
    files = {str(f.relative_to(root)): f.read_bytes() for pkg in ["serving", "tests", "bench"]
             for f in (root/pkg).glob("*.py")}
    files["sgl"] = checked(Path(binary))
    if mode in BLOCKS:
        worker, test = BLOCKS[mode]
        names = ["sgl", "serving/__init__.py", "serving/driver.py", f"serving/{worker}.py",
                 "tests/__init__.py", f"tests/{test}.py"]
        if mode == "mla-projected":
            names.append("tests/mla.py")
        files = {name: files[name] for name in names}
        if mode == "gqa":
            files["tests/gqa_configs.json"] = (root / "tests/gqa_configs.json").read_bytes()
    if mode in {"native", "native-eight", "native-tickets", "resources"}:
        if not frontend or not guards:
            raise ValueError("native requires a release frontend and host guards")
        files["front"] = Path(frontend).read_bytes()
    if mode == "cpu":
        files["protocols/route/index.py"] = (root / "protocols/route/index.py").read_bytes()
        if controller:
            files["protocols/spec/adapter.py"] = (root / "protocols/spec/adapter.py").read_bytes()
            files["spec"] = checked(Path(controller))
    if mode == "tier-native":
        files = {name: files[name] for name in (
            "sgl", "serving/__init__.py", "serving/compute_worker.py", "serving/driver.py",
            "serving/qwen.py", "serving/pd_device.py", "serving/tier_device.py",
            "tests/__init__.py", "tests/reactor.py", "tests/reactor_worker.py",
            "tests/pd_qwen.py", "tests/tier_qwen.py",
        )}
    if mode == "reactor":
        files = {name: files[name] for name in (
            "tests/__init__.py", "tests/reactor.py", "tests/reactor_worker.py",
            "serving/__init__.py", "serving/compute_worker.py", "serving/driver.py", "serving/qwen.py",
        )}
        files["sgl"] = checked(Path(binary))
    if mode in PROTOCOLS or mode in {"tier", "moe", "ep"}:
        lane = {"tier": "hicache", "moe": "ranks", "ep": "ranks"}.get(mode, mode)
        runtime, test = PROTOCOLS[lane]
        names = ["serving/driver.py", "serving/__init__.py", "tests/__init__.py",
                 f"serving/{runtime}.py", f"tests/{test}.py"]
        if mode == "route":
            names.extend(["serving/http_server.py", "tests/http_smoke.py"])
        elif mode in {"moe", "ep"}:
            names.extend(["serving/moe.py", "tests/moe_lab.py"])
            if mode == "ep":
                names.extend(["serving/ep.py", "tests/ep_lab.py", "tests/ep_check.py"])
        elif mode == "ranks":
            names.extend(["tests/hybrid_lab.py", "tests/hybrid_kernels.py"])
        else:
            names.extend(["serving/qwen.py", "serving/http_server.py",
                          "serving/serialized.py", "tests/http_smoke.py", "tests/worker_modes.py"])
            if lane == "hicache":
                names.append("serving/tier_backend.py")
                if mode == "tier":
                    names.extend(["serving/router.py", "tests/routing.py", "tests/tier_routing.py"])
            elif mode == "spec":
                names.append("serving/spec_backend.py")
        files = {name: files[name] for name in names}
        files.update({str(f.relative_to(root)): f.read_bytes()
                      for f in (root / "protocols" / lane).glob("*.py")})
        files["sgl"] = checked(Path(binary))
        files[lane] = checked(Path(controller))
        if mode == "tier":
            files["route"] = checked(Path(index))
            files["protocols/route/index.py"] = (root / "protocols/route/index.py").read_bytes()
    if mode == "hybrid":
        files = {name: data for name, data in files.items()
                 if name in {"sgl", "tests/__init__.py", "serving/__init__.py", "serving/driver.py"}
                 or name.startswith("tests/hybrid_")}
    if guards:
        for name in ["host_preflight.sh", "measure_guard.sh"]:
            files[name] = (Path(guards) / name).read_bytes()
    folder = Path(out)
    folder.mkdir(exist_ok=False, parents=True)
    manifest = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    manifest["tools/validate.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if mode == "hybrid":
        checker = root / "tools/check_hybrid.py"
        manifest["tools/check_hybrid.py"] = hashlib.sha256(checker.read_bytes()).hexdigest()
    (folder/"inputs.json").write_text(json.dumps(manifest, indent=2))
    start = time.monotonic()
    if mode in {"cpu", "route"}:
        code = cpu.remote(files, seeds)
    else:
        runner = hybrid if mode in {"hybrid", "pd", "split", "ranks", "moe", "ep"} else gpu
        code, evidence = runner.remote(files, mode)
        for name, blob in evidence.items():
            (folder/name).parent.mkdir(parents=True, exist_ok=True)
            (folder/name).write_bytes(blob)
    if mode == "hybrid" and not code:
        code = subprocess.run([sys.executable, str(checker), str(folder)]).returncode
    if mode == "moe" and not code:
        try:
            check_moe(folder)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"MoE receipt error: {exc}", file=sys.stderr)
            code = 1
    receipt = dict(mode=mode, exit_code=code, seconds=time.monotonic()-start)
    if mode == "hybrid":
        receipt["seed"] = 20261226
    elif mode == "cpu":
        receipt["seeds"] = seeds
    print(receipt)
    (folder/"receipt.json").write_text(json.dumps(receipt))
    if code:
        raise SystemExit(code)
