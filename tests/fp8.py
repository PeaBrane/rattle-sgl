"""Rattle plans and independent FP32 checks for the native TP1 FP8 block."""

import argparse
import os
import struct
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from tests.executor import executor_path
from tests.fixtures.driver import Driver
from tests.gpu_checks import gpu_report, require

SEED = 20261226
PROJECTIONS = ((36864, 7168), (7168, 18432))
STAGE_WIDTHS = (36864, 18432, 7168)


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


def read_exact(worker, size):
    data = worker.stdout.read(size)
    require(len(data) == size, f"short native FP8 response ({len(data)}/{size})")
    return data


def check_plans(driver, worker, fixtures, report):
    inputs = torch.randn(512, 7168, dtype=torch.bfloat16, device="cuda")
    inputs[0, :128] = 0
    prompt = list(range(143))
    require(driver.submit(1, prompt, 2), "admission failed")
    for step, (start, length) in enumerate(((0, 128), (128, 15), (143, 1))):
        rows = driver.plan()
        row, = rows
        require((row.rid, row.ticket, row.start, row.tokens) ==
                (1, step + 1, start, prompt[start:start + length]), "wrong plan")
        x = inputs[row.tokens]
        worker.stdin.write(struct.pack("<I", length))
        worker.stdin.write(x.view(torch.uint8).cpu().numpy().data)
        worker.stdin.flush()
        proxy, = struct.unpack("<I", read_exact(worker, 4))
        stages = []
        for width in STAGE_WIDTHS:
            data = bytearray(read_exact(worker, length * width * 2))
            stages.append(torch.frombuffer(data, dtype=torch.bfloat16).view(length, width).cuda())
        plan = dict(start=start, tokens=length, ticket=row.ticket, proxy=proxy)
        report["plans"].append(plan)
        plan["errors"] = check_values(x, fixtures, *stages)
        require(proxy == stages[-1][-1].argmax().item() % 256 + 256, "wrong native proxy ID")
        event, = driver.complete(rows, [proxy])
        require(event.token == (proxy if step else None) and event.finished == (step == 2),
                "scheduler publication or retirement mismatch")
        if event.token is not None:
            prompt.append(event.token)
    stats = report["scheduler"] = driver.stats()
    require(all(stats[key] == 0 for key in ("waiting", "active", "pinned", "committed")),
            "reservation leak")


def exercise(args, report):
    fixtures = [synthetic(n, k) for n, k in PROJECTIONS]
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "block.safetensors"
        weights = {}
        for name, (weight, scales) in zip(("gate_up", "down"), fixtures, strict=True):
            weights[f"{name}.weight"] = weight
            weights[f"{name}.weight_scale_inv"] = scales
        save_file(weights, archive)
        env = dict(os.environ, SGL_FP8_WEIGHTS=str(archive))
        cmd = [str(executor_path(args.worker)), "--probe", "fp8"]
        with closing(Driver(args.binary, 32, 16, 1, 128)) as driver, subprocess.Popen(
            cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        ) as worker:
            check_plans(driver, worker, fixtures, report)
            worker.stdin.write(struct.pack("<I", 0))
            worker.stdin.flush()
            require(not worker.stdout.read(), "trailing native FP8 response")
            require(worker.wait() == 0, "native FP8 probe failed")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="./sgl")
    parser.add_argument("--worker")
    parser.add_argument("--out", type=Path, default=Path("results/fp8.json"))
    args = parser.parse_args()
    report = dict(passed=False, seed=SEED, plans=[], scope="synthetic V3 TP1 dense MLP, proxy IDs",
                  backend="sgl-executor --probe fp8",
                  projections_nk=PROJECTIONS, weight_block=[128, 128], activation_group=128,
                  torch=torch.__version__, cuda=torch.version.cuda, weight_dtype="E4M3FN",
                  scale_dtype="float32", input_output_dtype="bfloat16")
    with gpu_report(args.out, report):
        report["gpu"] = torch.cuda.get_device_name(0)
        report["sm"] = torch.cuda.get_device_capability(0)
        require(report["sm"] >= (8, 9), "native FP8 requires SM89 or newer")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(SEED)
        exercise(args, report)


if __name__ == "__main__":
    main()
