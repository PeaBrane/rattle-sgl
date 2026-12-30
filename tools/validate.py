"""Send just project sources and the checked executable to a short-lived Modal app."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import modal

app = modal.App("rattle-sgl-validate", include_source=False)
cpu_image = modal.Image.debian_slim(python_version="3.13")
gpu_image = (
    modal.Image.from_registry("lmsysorg/sglang:v0.5.6.post2")
    .entrypoint([])
    .env({"HF_HUB_DISABLE_XET": "1", "MAX_JOBS": "4", "OMP_NUM_THREADS": "1"})
    .add_local_file(__file__, "/root/validate.py")
)
MODEL = "c1899de289a04d12100db370d81485cdf75e47ca"
BLOCKS = {"mla", "mla-projected", "gqa", "fp8", "dsa", "delta"}
SCALE = {"native-scale", "native-scale-smoke"}
BENCHMARKS = {"native", "native-eight", "native-tickets", "resources"} | SCALE
RADIX = {"radix", "radix-confirm", "radix-text"}
TWO_GPU = {"hybrid", "split", "tp-native", "moe", "ep"}
ONE_GPU = BENCHMARKS | RADIX | BLOCKS | {"gpu", "reactor", "spec-native", "tier-native", "mla-tier"}
CPU = {"cpu", "route", "ranks"}
EXECUTOR_MODES = (ONE_GPU - RADIX) | TWO_GPU | CPU


@app.function(image=cpu_image, cpu=(1, 3), memory=(2048, 4096), timeout=420, retries=0,
              max_containers=1, serialized=True)
def cpu(files, seeds, mode):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        # The serialized CPU function runs without this module on its image.
        for name, data in files.items():
            f = root / name
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        (root / "sgl").chmod(0o700)
        env = None
        if "executor" in files:
            (root / "executor").chmod(0o700)
            env = dict(os.environ, SGL_EXECUTOR=str(root / "executor"))
        checks = [("tests.adversarial", ["--binary", "./sgl", "--seeds", str(seeds), "--fork-matrix"]),
                  ("unittest", ["tests.test_compute_worker", "tests.native_bench", "tests.engine_resources"]),
                  ("tests.reactor", ["--binary", "./sgl"]),
                  ("tests.reactor_worker", ["--binary", "./sgl"]),
                  ("tests.tier_reactor", ["--binary", "./sgl"]),
                  ("tests.tier_pressure", ["--binary", "./sgl"]),
                  ("tests.tier_qwen", ["--binary", "./sgl", "--model", "mock", "--out", "tier.json",
                                       "--deadline", "135"]),
                  ("tests.pd_reactor", ["--binary", "./sgl"]),
                  ("tests.pd_qwen", ["--binary", "./sgl", "--model", "mock", "--out", "pd.json",
                                     "--deadline", "135"])]
        checks.extend((name, ["--binary", "./sgl"]) for name in (
            "tests.spec_reactor", "tests.tp_reactor", "tests.modes_ledger"
        ))
        if mode == "ranks":
            checks = [("tests.native_ranks", ["--binary", "./sgl", "--executor", "./executor"])]
        if "delta" in files:
            (root / "delta").chmod(0o700)
            checks.append(("tests.delta_guard_smoke", ["./delta"]))
        if "route" in files:
            (root / "route").chmod(0o700)
            args = ["./sgl", "./route"]
            if "front" in files:
                (root / "front").chmod(0o700)
                args.extend(["--frontend", "./front"])
            checks = [("protocols.route.test_index", ["./route"]), ("tests.local_index", args)]
        if "spec" in files:
            (root / "spec").chmod(0o700)
            checks.append(("tests.spec_batch", ["./sgl", "./spec"]))
        for name, args in checks:
            result = subprocess.run([sys.executable, "-m", name, *args], cwd=d, env=env, timeout=180)
            if result.returncode:
                return result.returncode
        return 0


def _stage_gpu_inputs(root, files):
    for name, data in files.items():
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    (root / "sgl").chmod(0o700)
    if "executor" in files:
        (root / "executor").chmod(0o700)
        return dict(os.environ, SGL_EXECUTOR=str(root / "executor"))


def _qwen_snapshot(root):
    from huggingface_hub import snapshot_download

    return snapshot_download("Qwen/Qwen3-0.6B", revision=MODEL,
                             allow_patterns=["*.json", "model.safetensors", "merges.txt"],
                             local_dir=str(root / "Qwen3-0.6B"))


def _read_evidence(results):
    return {str(f.relative_to(results)): f.read_bytes()
            for f in results.rglob("*") if f.is_file()}


@app.function(image=gpu_image, gpu="L4", cpu=(2, 8), memory=(8192, 32768), timeout=1200,
              retries=0, max_containers=1)
def gpu(files, mode):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        env = _stage_gpu_inputs(root, files)
        subprocess.run(["nvidia-smi"], check=True)
        results = root / "results"
        results.mkdir()
        if (root / "measure_guard.sh").exists():
            subprocess.run(["bash", "measure_guard.sh"], cwd=d, check=True)
            with (results / "host.txt").open("w") as log:
                subprocess.run(["bash", "host_preflight.sh"], cwd=d, stdout=log, check=True)
        model = "-"
        if mode not in BLOCKS and mode != "mla-tier" and mode not in RADIX:
            model = _qwen_snapshot(root)
        if mode == "gpu":
            cmd = ["tests.gpu_correctness", model, "--worker", "./executor"]
        elif mode in RADIX:
            cmd = ["bench.run", model, mode]
        elif mode in BENCHMARKS:
            (root / "front").chmod(0o700)
            if mode == "resources":
                cmd = ["bench.resource_run", model]
            elif mode in SCALE:
                cmd = ["bench.native_run", model, mode.removeprefix("native-")]
            else:
                workload = {"native-eight": "8", "native-tickets": "tickets"}.get(mode, "1")
                cmd = ["bench.native_run", model, workload]
        elif mode == "reactor":
            cmd = ["tests.reactor_worker", "--model", model, "--binary", "./sgl"]
        elif mode in {"spec-native", "tier-native"}:
            # Both aliases exercise the same compute oracle and both native paths.
            name = mode.removesuffix("-native")
            cmd = ["tests.native_modes", "--binary", "./sgl", "--worker", "./executor",
                   "--model", model, "--out", f"results/{name}.json"]
        elif mode == "mla-tier":
            cmd = ["tests.mla_copy", "--binary", "./sgl", "--worker", "./executor", "--mode", "tier",
                   "--out", "results/mla-tier.json"]
        elif mode in BLOCKS:
            test = mode.replace("-", "_")
            option = "--executor" if mode in {"gqa", "delta"} else "--worker"
            cmd = ["tests." + test, "--binary", "./sgl", option, "./executor",
                   "--out", f"results/{test}.json"]
            if mode in {"dsa", "delta"}:
                (root / mode).chmod(0o700)
                cmd.extend(["--guard", "./" + mode])
        else:
            raise ValueError(f"unknown GPU mode: {mode}")
        proc = subprocess.run([sys.executable, "-m", *cmd], cwd=d, env=env, timeout=1100,
                              stdout=subprocess.PIPE if mode == "gpu" else None)
        if mode == "gpu" and proc.stdout:
            (results / "gpu.json").write_bytes(proc.stdout)
        return proc.returncode, _read_evidence(results)


@app.function(image=gpu_image, gpu="L4:2",
              cpu=(4, 8), memory=(16384, 24576), timeout=600, retries=0, max_containers=1)
def hybrid(files, mode):
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        env = _stage_gpu_inputs(root, files)
        results = root / "results"
        results.mkdir()
        with (results / "devices.txt").open("w") as output:
            subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                            "--format=csv"], check=True, stdout=output)
        if mode == "split":
            model = _qwen_snapshot(root)
            budget = max(1, int(510 - (time.monotonic() - started)))
            command = [sys.executable, "-m", "tests.split_peer", "./sgl", "./executor", "--model", model]
        elif mode in {"hybrid", "tp-native"}:
            command = [sys.executable, "-m", "tests.tp_parity", "--binary", "./sgl",
                       "--executor", "./executor", "--output", "results"]
        elif mode in {"moe", "ep"}:
            (root / "ranks").chmod(0o700)
            command = [sys.executable, "-m", f"tests.{mode}_lab", "./sgl", "./ranks", "./executor"]
        else:
            raise ValueError(f"unknown two-GPU mode: {mode}")
        try:
            proc = subprocess.run(command, cwd=d, env=env, timeout=budget + 40 if mode == "split" else 555,
                                  stdout=subprocess.PIPE if mode == "split" else None)
            code = proc.returncode
            if mode == "split" and proc.stdout:
                (results / "pd.json").write_bytes(proc.stdout)
        except subprocess.TimeoutExpired:
            if mode != "split":
                raise
            code = 124
            (results / "timeout.txt").write_text("split test exceeded its cleanup deadline\n")
        return code, _read_evidence(results)


def checked(binary, protocol=None):
    data = binary.read_bytes()
    if not data or data != binary.with_name(binary.name + ".verdict").read_bytes():
        raise ValueError(f"verdict mismatch for {binary.name}")
    # A matching verdict can still belong to an older wire protocol.
    root = Path(__file__).resolve().parents[1]
    receipt = binary.parent / "inputs.sha256"
    if protocol:
        root = root / "protocols" / protocol
        receipt = binary.with_name(binary.name + ".inputs.sha256")
    if receipt.is_file():
        sources = [root / "BUILD.bazel"]
        for directory, pattern in (("src", "*.rt"), ("proofs", "*.antt"), ("specs", "*.antt")):
            sources.extend((root / directory).rglob(pattern))
        current = sorted(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root)}"
                         for f in sources)
        if current != sorted(receipt.read_text().splitlines()):
            raise ValueError(f"stale {protocol or 'scheduler'} inputs in {receipt}")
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
         controller: str = "", frontend: str = "", delta: str = "", executor: str = ""):
    if mode == "mla-split":
        raise ValueError("mla-split requires NIXL and CUDA-aware UCX, which this image does not configure")
    if mode not in ONE_GPU | TWO_GPU | CPU:
        raise ValueError(f"unknown validation mode: {mode}")
    if mode == "cpu" and seeds < 1:
        raise ValueError("expected at least one seed")
    if mode in {"route", "moe", "ep", "dsa", "delta"} and not controller:
        raise ValueError(f"{mode} requires a checked --controller")
    root = Path(__file__).resolve().parents[1]
    files = {str(f.relative_to(root)): f.read_bytes() for pkg in ("tests", "tests/fixtures", "bench")
             for f in (root/pkg).glob("*.py")}
    files["sgl"] = checked(Path(binary))
    if mode in BLOCKS:
        test = mode.replace("-", "_")
        names = ["sgl", "tests/fixtures/__init__.py", "tests/fixtures/driver.py", "tests/executor.py",
                 "tests/__init__.py", "tests/gpu_checks.py", f"tests/{test}.py"]
        if mode == "delta":
            names.extend(["tests/delta_guard.py", "tests/gqa.py"])
        if mode in {"mla-projected", "dsa"}:
            names.append("tests/mla.py")
        files = {name: files[name] for name in names}
        if mode in {"dsa", "delta"}:
            files[mode] = checked(Path(controller), mode)
        if mode in {"gqa", "delta"}:
            files["tests/gqa_configs.json"] = (root / "tests/gqa_configs.json").read_bytes()
    if mode in BENCHMARKS:
        if not frontend or not guards:
            raise ValueError("native requires a release frontend and host guards")
        files["front"] = Path(frontend).read_bytes()
    if mode == "cpu":
        if delta:
            files["delta"] = checked(Path(delta), "delta")
        if controller:
            files["protocols/spec/adapter.py"] = (root / "protocols/spec/adapter.py").read_bytes()
            files["spec"] = checked(Path(controller), "spec")
    if mode == "mla-tier":
        files = {name: files[name] for name in (
            "sgl", "tests/fixtures/__init__.py", "tests/fixtures/driver.py", "tests/__init__.py",
            "tests/executor.py", "tests/reactor.py", "tests/reactor_worker.py", "tests/gpu_checks.py",
            "tests/mla.py", "tests/mla_projected.py", "tests/mla_copy.py",
        )}
    if mode == "reactor":
        files = {name: files[name] for name in (
            "tests/__init__.py", "tests/reactor.py", "tests/reactor_worker.py",
            "tests/fixtures/__init__.py", "tests/fixtures/driver.py", "tests/executor.py", "sgl",
        )}
    if mode in {"route", "moe", "ep"}:
        lane = "route" if mode == "route" else "ranks"
        names = ["sgl", "tests/fixtures/driver.py", "tests/fixtures/__init__.py", "tests/__init__.py"]
        if mode == "route":
            names.extend(["tests/wire.py", "tests/local_index.py", "tests/executor.py",
                          "tests/reactor.py", "tests/reactor_worker.py", "tests/tier_reactor.py",
                          "tests/tier_pressure.py", "tests/native_device.py", "tests/lane_proxy.py"])
            if frontend:
                files["front"] = Path(frontend).read_bytes()
                names.extend(["front", "tests/native_frontend.py"])
        else:
            names.extend(["tests/executor.py", "tests/moe_lab.py"])
            if mode == "ep":
                names.extend(["tests/ep_lab.py", "tests/ep_check.py"])
        files = {name: files[name] for name in names}
        files.update({str(f.relative_to(root)): f.read_bytes()
                      for f in (root / "protocols" / lane).glob("*.py")})
        files[lane] = checked(Path(controller), lane)
    if mode in EXECUTOR_MODES:
        if not executor:
            raise ValueError(f"{mode} requires a Linux release --executor")
        files["executor"] = Path(executor).read_bytes()
        if not files["executor"].startswith(b"\x7fELF"):
            raise ValueError("expected a Linux ELF sgl-executor")
    if guards:
        for name in ["host_preflight.sh", "measure_guard.sh"]:
            files[name] = (Path(guards) / name).read_bytes()
    folder = Path(out)
    folder.mkdir(exist_ok=False, parents=True)
    manifest = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    manifest["tools/validate.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (folder/"inputs.json").write_text(json.dumps(manifest, indent=2))
    start = time.monotonic()
    if mode in CPU:
        code = cpu.remote(files, seeds, mode)
    else:
        runner = hybrid if mode in TWO_GPU else gpu
        code, evidence = runner.remote(files, mode)
        for name, blob in evidence.items():
            (folder/name).parent.mkdir(parents=True, exist_ok=True)
            (folder/name).write_bytes(blob)
    if mode == "moe" and not code:
        try:
            check_moe(folder)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"{mode} receipt error: {exc}", file=sys.stderr)
            code = 1
    receipt = dict(mode=mode, exit_code=code, seconds=time.monotonic()-start)
    if mode == "cpu":
        receipt["seeds"] = seeds
    print(receipt)
    (folder/"receipt.json").write_text(json.dumps(receipt))
    if code:
        raise SystemExit(code)
