"""Compare native projected MLA with a dense, unabsorbed oracle."""

import argparse
import math
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from tests.fixtures.driver import Driver
from tests.gpu_checks import gpu_report, require
from tests.mla import CHUNK, DTYPE, MAX_REL_L2, PAGE, PAGES, SEED, Trial, compare, native_probe, result


@dataclass(frozen=True)
class Geometry:
    hidden: int
    heads: int
    q_rank: int
    nope: int
    value: int
    eps: float
    max_positions: int

    def weight_shapes(self):
        return {
            "q_a_proj.weight": (self.q_rank, self.hidden),
            "q_a_layernorm.weight": (self.q_rank,),
            "q_b_proj.weight": (self.heads * (self.nope + 64), self.q_rank),
            "kv_a_proj_with_mqa.weight": (576, self.hidden),
            "kv_a_layernorm.weight": (512,),
            "kv_b_proj.weight": (self.heads * (self.nope + self.value), 512),
            "o_proj.weight": (self.hidden, self.heads * self.value),
        }


# Independent dimensions and precomputed floor/ceil YaRN boundaries.
CASES = {
    "v3-r1": (Geometry(7168, 128, 1536, 128, 128, 1e-6, 163840), (10000, 40, 10, 23)),
    "kimi-k2": (Geometry(7168, 64, 1536, 128, 128, 1e-6, 131072), (50000, 32, 19, 20)),
    "glm-4.7-flash": (Geometry(2048, 20, 768, 192, 256, 1e-5, 202752), (1000000, 1, 0, 1)),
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


class ProjectionTrial(Trial):
    """Reuse only the scheduler transcript and ticket/retirement checks of Trial.run."""

    def __init__(self, driver, report, case):
        self.driver, self.report, self.ticket = driver, report, 0
        cfg, self.rope = CASES[case]
        self.cfg = cfg
        self.scale = (1 + math.log(self.rope[1]) / 10) ** 2 / math.sqrt(cfg.nope + 64)
        self.hidden = torch.randn(512, cfg.hidden, device="cuda").to(DTYPE)
        self.hidden[0] *= 0.002  # Exercise the model-specific RMSNorm epsilon.
        self.w = {}
        for key, shape in cfg.weight_shapes().items():
            x = torch.randn(shape, device="cuda")
            self.w[key] = (x / math.sqrt(shape[1]) if x.ndim == 2 else 1 + x / 8).to(DTYPE)
        self.cache = torch.full((PAGES, PAGE, 576), torch.nan, dtype=DTYPE, device="cuda")

    def positions(self):
        # Projection-only check. No KV allocation or long-sequence attention claim.
        positions = [0, 4095, 4096, 4097, self.cfg.max_positions - 1]
        self.request({"positions": positions})
        n = len(positions)
        h = self.hidden[:n]
        q = result(self.directory, "query", (n, self.cfg.heads, self.cfg.nope + 64))
        kv = result(self.directory, "packed", (n, 576))
        target = reference(h, positions, self.cfg, self.rope, self.w)
        parts = (q[..., :-64], q[..., -64:], kv[..., :512], kv[..., 512:])
        errors = {k: compare(k, a, b) for k, a, b in zip(
            ("q_nope", "q_rope", "latent", "k_rope"), parts, target, strict=True)}
        return {"positions": positions, "errors": errors}

    def execute(self, rows, histories):
        plan = {"rows": [asdict(r) for r in rows], "errors": [], "proxy_ids": []}
        self.request(plan["rows"])
        before = self.cache
        self.cache = result(self.directory, "cache", before.shape)
        count = sum(len(r.tokens) for r in rows)
        actual = result(self.directory, "output", (count, self.cfg.hidden))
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


def exercise(trial):
    driver, report = trial.driver, trial.report
    report["projection"] = trial.positions()
    history, cold = trial.run({1: list(range(158))}, [])
    _, resumed = trial.run({2: history[1] + [229, 230]}, cold[0].pages)
    trial.request({"clear": resumed[0].pages[-1]})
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
    parser.add_argument("--worker")
    parser.add_argument("--out", type=Path, default=Path("results/mla-projected.json"))
    args = parser.parse_args()
    report = {"passed": False, "cases": {}, "torch": torch.__version__, "cuda": torch.version.cuda,
              "backend": "native", "seed": SEED, "max_rel_l2": MAX_REL_L2,
              "tp": 1, "pages": PAGES, "page_size": PAGE, "chunk": CHUNK,
              "scope": "Synthetic BF16 single-layer attention with proxy IDs, long positions projection only"}
    with gpu_report(args.out, report):
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
        report["gpu"] = torch.cuda.get_device_name(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        for name in ([args.case] if args.case else CASES):
            torch.manual_seed(SEED)
            case = {"passed": False, "config": asdict(CASES[name][0]), "plans": []}
            report["cases"][name] = case
            with closing(Driver(args.binary, PAGES, PAGE, 2, CHUNK)) as driver:
                trial = ProjectionTrial(driver, case, name)
                with native_probe(args.worker, name, {"hidden": trial.hidden, **trial.w}) as probe:
                    trial.request, trial.directory = probe
                    exercise(trial)
            case["passed"] = True


if __name__ == "__main__":
    main()
