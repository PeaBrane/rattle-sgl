"""Synthetic TP1 DeepSeek-V3 dense FFN, scheduled by Rattle on one L4."""

import argparse
import hashlib
import json
import tempfile
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F
from sglang.srt.layers.quantization import fp8_kernel
from torch.profiler import ProfilerActivity, profile

from serving.driver import Driver
from serving.fp8 import BlockFP8, DenseFP8

SEED = 20261226
PROJECTIONS = ((36864, 7168), (7168, 18432))
MMA = "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"
QUANT, GEMM = "_per_token_group_quant_8bit", "_w8a8_block_fp8_matmul"


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def synthetic(n, k):
    # Draw quantized weights directly. Nonuniform scales on both axes detect
    # per-channel, per-tensor, transposed and reciprocal scale errors.
    raw = torch.randn(n, k, device="cuda").mul_(96).clamp_(-448, 448)
    scale = torch.empty(n // 128, k // 128, device="cuda").uniform_(0.25, 1.75)
    return raw.to(torch.float8_e4m3fn), scale / (96 * k**0.5)


def reference(x, weights):
    # Reconstruct both operands before a single FP32 GEMM, unlike the fused
    # kernel which rescales each partial product inside its reduction.
    groups = x.float().view(len(x), -1, 128)
    step = groups.abs().amax(-1, keepdim=True).clamp_min_(1e-10) / 448
    codes = (groups / step).clamp_(-448, 448).to(torch.float8_e4m3fn)
    x_dequant = (codes.float() * step).reshape_as(x)
    weight, grid = weights
    scales = grid.repeat_interleave(128, 0).repeat_interleave(128, 1)
    return F.linear(x_dequant, weight.float().mul_(scales))


def compare(name, actual, expected, limit):
    require(actual.shape == expected.shape and actual.dtype == torch.bfloat16 and actual.is_cuda,
            f"{name} output layout")
    delta = actual.float() - expected
    rel = (delta.norm(dim=1) / expected.norm(dim=1).clamp_min(1e-10)).max().item()
    require(rel <= limit, f"{name} worst row relative L2 {rel} > {limit}")
    return dict(max_row_rel_l2=rel, limit=limit, max_abs=delta.abs().max().item())


def check_values(x, fixtures, gate_up, activated, out):
    packed = reference(x, fixtures[0])
    gate, up = gate_up.float().chunk(2, dim=1)
    ref_gate, ref_up = packed.bfloat16().float().chunk(2, dim=1)
    middle = (F.silu(ref_gate) * ref_up).bfloat16()
    return {
        "gate_up": compare("gate/up", gate_up, packed, 0.015),
        "silu_mul": compare("SwiGLU", activated, F.silu(gate) * up, 0.006),
        "down": compare("down", out, reference(activated, fixtures[1]), 0.015),
        "integrated": compare("dense", out, reference(middle, fixtures[1]), 0.045),
    }


def launches(prof, m):
    with tempfile.TemporaryDirectory() as directory:
        trace = Path(directory) / "trace.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    observed = [dict(name=e["name"], grid=e["args"].get("grid"), block=e["args"].get("block"))
                for e in kernels if e["name"] in (QUANT, GEMM)]
    expected = []
    for n, k in PROJECTIONS:
        configs = fp8_kernel.get_w8a8_block_fp8_configs(n, k, 128, 128)
        cfg = configs[min(configs, key=lambda size: abs(size - m))] if configs else {
            "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "num_warps": 4,
        }
        bm, bn = cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"]
        require(cfg["BLOCK_SIZE_K"] == 128, f"unexpected reduction tile {cfg}")
        grid = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
        expected.append(dict(name=QUANT, grid=[m * (k // 128), 1, 1], block=[32, 1, 1]))
        expected.append(dict(name=GEMM, grid=[grid, 1, 1], block=[32 * cfg["num_warps"], 1, 1]))
    require(observed == expected, f"unexpected launches {observed}, expected {expected}")
    return observed


def check_compiled():
    # Pinned Triton 3.5.1. Check every specialization in this fresh process,
    # since a CUDA kernel name alone cannot rule out FP16 operand promotion.
    cache = fp8_kernel._w8a8_block_fp8_matmul.device_caches[torch.cuda.current_device()][0]
    require(cache, "no compiled Triton GEMM")
    evidence = []
    for compiled in cache.values():
        ptx = compiled.asm["ptx"]
        require(compiled.name == GEMM and MMA in ptx, "missing native FP8 MMA in GEMM PTX")
        evidence.append(dict(mma=MMA, count=ptx.count(MMA), hash=compiled.hash,
                             ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest()))
    return evidence


def exercise(driver, report):
    fixtures = [synthetic(n, k) for n, k in PROJECTIONS]
    layer = DenseFP8(*(BlockFP8(w.clone(), scale.clone()) for w, scale in fixtures))
    inputs = torch.randn(512, 7168, dtype=torch.bfloat16, device="cuda")
    inputs[0, :128] = 0
    # Initialize Triton before tracing. The actual plans are profiled separately.
    layer.forward(inputs[:1])
    torch.cuda.synchronize()
    prompt = list(range(143))
    require(driver.submit(1, prompt, 2), "admission failed")
    for step, (start, length) in enumerate(((0, 128), (128, 15), (143, 1))):
        rows = driver.plan()
        row, = rows
        require((row.rid, row.ticket, row.start, row.tokens) ==
                (1, step + 1, start, prompt[start:start + length]), "wrong plan")
        x = inputs[row.tokens]
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            stages = layer.stages(x)
            torch.cuda.synchronize()
        plan = dict(start=start, tokens=length, ticket=row.ticket, launches=launches(prof, length))
        report["plans"].append(plan)
        plan["errors"] = check_values(x, fixtures, *stages)
        proxy = stages[-1][-1].argmax().item() % 256 + 256
        torch.cuda.synchronize()
        event, = driver.complete(rows, [proxy])
        require(event.token == (proxy if step else None) and event.finished == (step == 2),
                "scheduler publication or retirement mismatch")
        if event.token is not None:
            prompt.append(event.token)
    report["compiled"] = check_compiled()
    stats = report["scheduler"] = driver.stats()
    require(all(stats[key] == 0 for key in ("waiting", "active", "pinned", "committed")),
            "reservation leak")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="./sgl")
    parser.add_argument("--out", type=Path, default=Path("results/fp8.json"))
    args = parser.parse_args()
    report = dict(passed=False, seed=SEED, plans=[], scope="synthetic V3 TP1 dense MLP, proxy IDs",
                  projections_nk=PROJECTIONS, weight_block=[128, 128], activation_group=128,
                  torch=torch.__version__, cuda=torch.version.cuda, weight_dtype="E4M3FN",
                  scale_dtype="float32", input_output_dtype="bfloat16")
    try:
        for package, pin in (("sglang", "0.5.6.post2"), ("triton", "3.5.1"), ("sgl-kernel", "0.3.19")):
            report[package] = version(package)
            require(report[package].split("+")[0] == pin, f"expected {package} {pin}")
        report["gpu"] = torch.cuda.get_device_name(0)
        report["sm"] = torch.cuda.get_device_capability(0)
        require(report["sm"] == (8, 9), "expected SM89, target NVIDIA L4")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(SEED)
        with closing(Driver(args.binary, 32, 16, 1, 128)) as driver:
            exercise(driver, report)
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
