"""Synthetic full-width MLA, unabsorbed reference and FA2 launch checks."""

import argparse
import json
import math
import tempfile
from contextlib import closing
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from serving.driver import Driver, Row
from serving.mla import DEEPSEEK_R1, DEEPSEEK_V3, GLM_47_FLASH, KIMI_K2, ProjectedMLA
from tests.mla import CHUNK, DTYPE, MAX_REL_L2, PAGE, PAGES, SEED, Trial, compare, require

# Independent expected dimensions and precomputed floor/ceil YaRN boundaries.
# R1 and V3 have identical attention geometry. Execute that case once.
CASES = {
    "v3-r1": (DEEPSEEK_V3, (7168, 128, 1536, 128, 128, 1e-6, 163840), (10000, 40, 10, 23)),
    "kimi-k2": (KIMI_K2, (7168, 64, 1536, 128, 128, 1e-6, 131072), (50000, 32, 19, 20)),
    "glm-4.7-flash": (GLM_47_FLASH, (2048, 20, 768, 192, 256, 1e-5, 202752), (1000000, 1, 0, 1)),
}


def reference(hidden, positions, cfg, rope, w):
    """FP32 projection with BF16 interfaces, scalar frequencies and complex rotation."""
    theta, factor, lo, hi = rope
    freq = []
    for i in range(32):
        ratio = min(1, max(0, (i - lo) / (hi - lo)))
        freq.append(theta ** (-i / 32) * (1 - ratio + ratio / factor))
    phase = torch.tensor([[p * f for f in freq] for p in positions], device="cuda", dtype=torch.float64)
    cis = torch.polar(torch.ones_like(phase), phase)

    def rotate(x):
        z = torch.view_as_complex(x.double().contiguous().view(*x.shape[:-1], 32, 2))
        return torch.view_as_real(z * cis[:, None]).flatten(-2).to(DTYPE)

    def linear(x, name):
        return (x.float() @ w[name + ".weight"].float().T).to(DTYPE)

    def norm(x, name):
        x = x.float()
        rms = (x.square().mean(-1, keepdim=True) + cfg.eps).sqrt()
        return ((x / rms) * w[name + ".weight"].float()).to(DTYPE)

    qa = norm(linear(hidden, "q_a_proj"), "q_a_layernorm")
    q = linear(qa, "q_b_proj").reshape(len(hidden), cfg.heads, cfg.nope + 64)
    kv = linear(hidden, "kv_a_proj_with_mqa")
    c = norm(kv[:, :512], "kv_a_layernorm")
    return q[..., :-64], rotate(q[..., -64:]), c, rotate(kv[:, None, -64:])[:, 0]


def dense(parts, start, cfg, scale, w):
    q, qr, c, kr = parts
    kv = F.linear(c.float(), w["kv_b_proj.weight"].float()).view(len(c), cfg.heads, -1)
    k, v = kv.split((cfg.nope, cfg.value), -1)
    keys = torch.cat((k, kr[:, None].float().expand(-1, cfg.heads, -1)), -1)
    queries = torch.cat((q[start:], qr[start:]), -1).float()
    logits = torch.einsum("thd,shd->hts", queries, keys) * scale
    future = torch.ones_like(logits, dtype=torch.bool).triu(diagonal=start + 1)
    probs = logits.masked_fill(future, -torch.inf).softmax(-1)
    values = torch.einsum("hts,shv->thv", probs, v)
    return F.linear(values.flatten(1), w["o_proj.weight"].float())


def launch(prof, heads, rows):
    with tempfile.TemporaryDirectory() as directory:
        trace = Path(directory) / "mla.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    mla = [e for e in events if e.get("cat") == "kernel" and "BatchMLAPagedAttentionKernel" in e["name"]]
    require(len(mla) == 1, f"expected exactly one FA2 MLA launch, got {len(mla)}")
    grid, block = (mla[0]["args"][k] for k in ("grid", "block"))
    # FlashInfer 0.5.3 MLAPlan divides total packed Q length by batch size.
    cluster = 2 if sum(len(r.tokens) for r in rows) * heads // len(rows) > 64 else 1
    expected = [cluster, torch.cuda.get_device_properties(0).multi_processor_count // cluster, 1]
    require(grid == expected and block == [32, 4, 2], f"unexpected FA2 grid {grid} or block {block}")
    return {"name": mla[0]["name"], "grid": grid, "expected_grid": expected, "block": block}


class ProjectionTrial(Trial):
    """Reuse only the scheduler transcript and ticket/retirement checks of Trial.run."""

    def __init__(self, driver, report, case):
        self.driver, self.report, self.ticket = driver, report, 0
        cfg, dims, self.rope = CASES[case]
        self.cfg = cfg
        require((cfg.hidden, cfg.heads, cfg.q_rank, cfg.nope, cfg.value, cfg.eps, cfg.max_positions)
                == dims, f"bad {case} geometry")
        self.scale = (1 + math.log(self.rope[1]) / 10) ** 2 / math.sqrt(cfg.nope + 64)
        require(math.isclose(cfg.scale, self.scale, rel_tol=1e-14), "bad pre-absorption scale")
        self.hidden = torch.randn(512, cfg.hidden, device="cuda").to(DTYPE)
        self.hidden[0] *= 0.002  # Exercise the model-specific RMSNorm epsilon.
        self.w = {}
        for key, shape in cfg.weight_shapes().items():
            x = torch.randn(shape, device="cuda")
            self.w[key] = (x / math.sqrt(shape[1]) if x.ndim == 2 else 1 + x / 8).to(DTYPE)
        self.layer = ProjectedMLA(cfg, self.w, PAGES, PAGE)
        self.cache = self.layer.paged.cache
        require(self.cache.shape == (PAGES, PAGE, 576), "unexpected MLA page layout")
        self.cache.fill_(torch.nan)

    def positions(self):
        # Projection-only check. No KV allocation or long-sequence attention claim.
        positions = [0, 4095, 4096, 4097, self.cfg.max_positions - 1]
        rows = [Row(i + 1, i + 1, pos, [], [i]) for i, pos in enumerate(positions)]
        h = self.hidden[:len(rows)]
        q, kv = self.layer.project(rows, h)
        target = reference(h, positions, self.cfg, self.rope, self.w)
        parts = (q[..., :-64], q[..., -64:], kv[..., :512], kv[..., 512:])
        errors = {k: compare(k, a, b) for k, a, b in zip(
            ("q_nope", "q_rope", "latent", "k_rope"), parts, target, strict=True)}
        rows[-1].start += 1
        try:
            self.layer.project(rows, h)
        except ValueError:
            return {"positions": positions, "errors": errors}
        raise AssertionError("out-of-range projection accepted")

    def execute(self, rows, histories):
        ids = [t for row in rows for t in row.tokens]
        before = self.cache.clone()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            actual = self.layer.forward(rows, self.hidden[ids])
            torch.cuda.synchronize()
        plan = {"rows": [asdict(r) for r in rows], "launch": launch(prof, self.cfg.heads, rows),
                "errors": [], "proxy_ids": []}
        self.report["plans"].append(plan)
        offset = 0
        for row in rows:
            history = histories[row.rid]
            parts = reference(self.hidden[history], range(len(history)), self.cfg, self.rope, self.w)
            target = dense(parts, row.start, self.cfg, self.scale, self.w)
            end = offset + len(row.tokens)
            stored = self.cache[row.pages].flatten(0, 1)[:len(history)]
            plan["errors"].append({
                "output": compare("output", actual[offset:end], target),
                "latent": compare("latent", stored[:, :512], parts[2]),
                "k_rope": compare("k_rope", stored[:, 512:], parts[3]),
            })
            for i in range(row.start, len(history)):
                slot = (row.pages[i // PAGE], i % PAGE)
                before[slot] = self.cache[slot]
            plan["proxy_ids"].append(256 + actual[end - 1, :256].argmax().item())
            offset = end
        torch.testing.assert_close(self.cache, before, rtol=0, atol=0, equal_nan=True)
        torch.cuda.synchronize()
        return plan["proxy_ids"]


def exercise(driver, report, name):
    trial = ProjectionTrial(driver, report, name)
    report["projection"] = trial.positions()
    history, cold = trial.run({1: list(range(158))}, [])
    _, resumed = trial.run({2: history[1] + [229, 230]}, cold[0].pages)
    trial.cache[resumed[0].pages[-1]].fill_(torch.nan)
    prefix = list(range(CHUNK))
    trial.run({3: prefix + list(range(160, 179)), 4: prefix + list(range(192, 223))},
              cold[0].pages[:CHUNK // PAGE])
    report["scheduler"] = stats = driver.stats()
    require(stats["hits"] == 160 + 2 * CHUNK, "incorrect reuse")
    require(all(stats[k] == 0 for k in ("active", "waiting", "pinned", "committed")), "failed drain")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="./sgl")
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--out", type=Path, default=Path("results/mla-projected.json"))
    args = parser.parse_args()
    report = {"passed": False, "cases": {}, "torch": torch.__version__, "cuda": torch.version.cuda,
              "flashinfer": version("flashinfer-python"), "seed": SEED, "max_rel_l2": MAX_REL_L2,
              "tp": 1, "pages": PAGES, "page_size": PAGE, "chunk": CHUNK,
              "scope": "Synthetic BF16 single-layer attention with proxy IDs, long positions projection only"}
    try:
        require(DEEPSEEK_R1 == DEEPSEEK_V3, "unexpected R1 attention geometry")
        require(report["flashinfer"].split("+")[0] == "0.5.3", "requires FlashInfer 0.5.3")
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
        report["gpu"] = torch.cuda.get_device_name(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        for name in ([args.case] if args.case else CASES):
            torch.manual_seed(SEED)
            case = {"passed": False, "config": asdict(CASES[name][0]), "plans": []}
            report["cases"][name] = case
            with closing(Driver(args.binary, PAGES, PAGE, 2, CHUNK)) as driver:
                exercise(driver, case, name)
            case["passed"] = True
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
