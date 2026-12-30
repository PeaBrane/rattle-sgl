"""Native DSA indexer against unpaged projections, FP64 scores and Rattle."""

import argparse
import hashlib
import math
import subprocess
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from tests.fixtures.driver import Driver
from tests.gpu_checks import gpu_report, require
from tests.mla import native_probe, result

SEED, PAGES, PAGE, PREFIX = 20261226, 41, 64, 2176
PREFILL = PREFIX + 1
DEFAULT = ("deepseek-v3.2", "glm-5", "glm-5.2")


@dataclass(frozen=True)
class Profile:
    tag: int
    hidden: int
    rank: int
    heads: int
    eps: float
    theta: int


PROFILES = {
    "deepseek-v3.2": Profile(1, 7168, 1536, 64, 1e-6, 10_000),
    "glm-5": Profile(2, 6144, 2048, 32, 1e-5, 1_000_000),
    "glm-5.1": Profile(3, 6144, 2048, 32, 1e-5, 1_000_000),
    "glm-5.2": Profile(4, 6144, 2048, 32, 1e-5, 8_000_000),
    "glm-5.3": Profile(5, 6144, 2048, 32, 1e-5, 8_000_000),
}


def fixtures(cfg):
    def weight(m, n):
        return (torch.randn(m, n, device="cuda") / math.sqrt(n)).bfloat16()

    weights = dict(qa=weight(cfg.rank, cfg.hidden), qb=weight(128 * cfg.heads, cfg.rank),
                   key=weight(128, cfg.hidden), heads=weight(cfg.heads, cfg.hidden).float(),
                   gain=1 + torch.randn(cfg.rank, device="cuda") / 8,
                   scale=1 + torch.randn(128, device="cuda") / 8,
                   bias=torch.randn(128, device="cuda") / 8)
    return torch.randn(PREFILL + 130, cfg.hidden, device="cuda").bfloat16(), weights


def reference(history, start, cfg, w):
    """Unpaged projections with explicit statistics, complex RoPE and a dense Hadamard."""
    x = history[start:].float()
    qr = (x @ w["qa"].float().T).bfloat16().float()
    qr = (qr / (qr.square().mean(1, keepdim=True) + cfg.eps).sqrt() * w["gain"]).bfloat16()
    q = (qr.float() @ w["qb"].float().T).bfloat16().view(len(qr), cfg.heads, 128)
    k = (history.float() @ w["key"].float().T).bfloat16().float()
    k = k - k.mean(1, keepdim=True)
    k = (k / (k.square().mean(1, keepdim=True) + 1e-6).sqrt() * w["scale"] + w["bias"]).bfloat16()
    weights = x @ w["heads"].T * cfg.heads ** -0.5
    freq = []
    for j in range(32):
        blend = min(1, max(0, (j - 10) / 13)) if cfg.tag == 1 else 0
        freq.append(cfg.theta ** (-j / 32) * (1 - blend + blend / 40))
    phase = (torch.arange(len(k), device="cuda")[:, None]
             * torch.tensor(freq, dtype=torch.float64, device="cuda"))
    cis = torch.polar(torch.ones_like(phase), phase)
    if cfg.tag == 1:
        h = torch.ones((1, 1), device="cuda")
        for _ in range(7):
            h = torch.kron(h, torch.tensor([[1., 1.], [1., -1.]], device="cuda"))

    def transform(y, offset):
        head = y[..., :64].double()
        if cfg.tag == 1:
            head = head.reshape(*y.shape[:-1], 2, 32).transpose(-2, -1)
        pairs = torch.view_as_complex(head.contiguous().view(*y.shape[:-1], 32, 2))
        rotated = torch.view_as_real(pairs * cis[offset:, None])
        if cfg.tag == 1:
            rotated = rotated.transpose(-2, -1)
        out = torch.cat((rotated.flatten(-2).bfloat16(), y[..., 64:]), -1).float()
        if cfg.tag != 1:
            return out
        out = (out @ h / math.sqrt(128)).bfloat16().float()
        fraction, exponent = torch.frexp(out.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448)
        step = torch.ldexp(torch.ones_like(fraction), exponent - (fraction == 0.5).int())
        return (out / step).to(torch.float8_e4m3fn).float() * step

    return transform(q, start), transform(k[:, None], 0)[:, 0], weights


def error(name, actual, expected, limit):
    diff = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-9)
    value = diff.item()
    require(value <= limit, f"{name} relative L2 {value} exceeds {limit}")
    return value


def score_reference(q, keys, weights):
    # Limit temporary storage on L4. Accumulate dot products and head sums in FP64.
    parts = []
    k64 = keys.double()
    for i in range(0, len(q), 64):
        logits = torch.einsum("qhd,kd->qhk", q[i:i + 64].double(), k64)
        parts.append((logits.relu_() * weights[i:i + 64, :, None].double()).sum(1) / math.sqrt(128))
    return torch.cat(parts)


def validate(observed, history, row, cfg, weights):
    selection, scores, q, keys, heads = observed
    require(tuple(scores.shape) == (len(row.tokens), len(history)), "wrong score matrix")
    projected = reference(history, row.start, cfg, weights)
    errors = {name: error(name, actual, want, limit) for name, actual, want, limit in zip(
        ("query", "key", "weight"), (q, keys, heads), projected, (0.01, 0.01, 0.0001), strict=True)}
    valid = torch.ones_like(scores, dtype=torch.bool).tril(diagonal=row.start)
    require(torch.isfinite(scores[valid]).all().item() and torch.isneginf(scores[~valid]).all().item(),
            "invalid causal mask or scores")
    oracle = score_reference(q, keys, heads)
    score_error = (scores[valid].double() - oracle[valid]).abs().amax().item()
    require(score_error < 3e-5, f"FP64 score error {score_error}")
    errors["integrated"] = error("integrated", scores[valid], score_reference(*projected)[valid], 0.02)

    # Exact selection by value, including ties. Full CPU sort shares no CUDA selection code.
    choices, matrix = selection.cpu(), scores.cpu()
    sorted_scores = matrix.sort(dim=1, descending=True, stable=True).values[:, :2048]
    require(choices.shape == sorted_scores.shape, "wrong selection width")
    require(torch.equal(choices == -1, torch.isneginf(sorted_scores)), "padding drift")
    selected = choices >= 0
    order = choices.sort(dim=1).values
    require(not ((order[:, 1:] == order[:, :-1]) & (order[:, 1:] >= 0)).any().item(),
            "repeated token in top-k")
    require(torch.equal(matrix.gather(1, choices.clamp_min(0))[selected], sorted_scores[selected]),
            "selection differs from full CPU sort")
    counts = torch.arange(row.start + 1, len(history) + 1).clamp_max(2048)
    require(torch.equal(selected.sum(1), counts), "causal row length mismatch")

    # Compare membership against FP64 as well, permitting only differences at the cutoff.
    long_rows = torch.arange(row.start, len(history), device="cuda") >= 2048
    visible = oracle.masked_fill(~valid, -torch.inf)[long_rows]
    picks = selection[long_rows]
    min_taken = visible.gather(1, picks).amin(1)
    max_missed = visible.scatter(1, picks, -torch.inf).amax(1)
    inversion = (max_missed - min_taken).max().item()
    require(inversion <= 2 * score_error + 1e-12, f"FP64 selection inversion {inversion}")
    require((choices[-1] >= 2048).any().item(), "selection never reaches beyond dense prefix")
    return dict(relative_l2=errors, max_abs_score_error=score_error,
                max_fp64_cutoff_inversion=inversion, sparse_rows=int(long_rows.sum().item()),
                fp64_cutoff_ties_or_inversions=int((min_taken <= max_missed).sum().item()),
                exact_cpu_sort_rows=len(choices))


def replay(selection, row, model, slots, guard, export):
    # Last sparse row of each actual scheduler operation, with all selected ranks.
    end = row.start + len(row.tokens)
    consumer = 5 if model >= 4 else 2
    picks = selection[-1].cpu().tolist()
    require(len(picks) == 2048 and min(picks) >= 0 and len(set(picks)) == 2048, "bad sparse row")
    words = [model, row.rid, row.ticket, row.start, end,
             consumer, len(slots), *slots, *picks]
    line = " ".join(map(str, words)) + "\n"
    export.write(line)
    export.flush()
    expected = [slots[t // PAGE] * PAGE + t % PAGE for t in picks]
    if guard:
        run = subprocess.run([guard], input=line, capture_output=True, text=True, timeout=15)
        require(run.returncode == 0, f"DSA guard failed, exit {run.returncode}, {run.stderr[:500]}")
        require(list(map(int, run.stdout.split())) == expected, "Rattle slot mismatch")
    return dict(row_sha256=hashlib.sha256(line.encode()).hexdigest(), position=end - 1,
                checked_slots=len(picks) if guard else 0, consumer=consumer, producer=2)


def exercise(driver, cfg, report, guard, export, probe, hidden, weights):
    request, directory = probe
    quantized = cfg.tag == 1
    shape = (PAGES, PAGE, 128)
    cache = torch.full(shape, 127 if quantized else torch.nan,
                       dtype=torch.uint8 if quantized else torch.bfloat16, device="cuda")
    scales = torch.full((PAGES, PAGE, 1), torch.nan, device="cuda")
    parent = list(range(PREFILL))
    fork = list(range(PREFIX)) + list(range(PREFILL + 1, PREFILL + 130))
    require(driver.submit(1, parent, 2), "prefill admission failed")
    for name, rid, start, ids in (("prefill", 1, 0, parent),
                                  ("decode", 1, PREFILL, parent + [PREFILL]),
                                  ("fork", 2, PREFIX, fork)):
        if rid == 2:
            require(driver.submit(2, fork, 1), "fork admission failed")
        row, = driver.plan()
        require((row.rid, row.start, row.tokens) == (rid, start, ids[start:]), "unexpected plan")
        # Fixed bijection across all plans, preserving the scheduler's logical sharing.
        slots = [(11 * p + 7) % PAGES for p in row.pages]
        require(slots != row.pages and len(set(slots)) == len(slots), "identity or aliased table")
        if name == "prefill":
            shared = slots[:PREFIX // PAGE]
        else:
            require(slots[:PREFIX // PAGE] == shared, "prefix was remapped")
        before, old_scales = cache, scales
        history = hidden[ids]
        entry = dict(operation=name, ticket=row.ticket, rid=rid, start=start, q=len(row.tokens),
                     k=len(ids), pages=row.pages, physical=slots)
        report["plans"].append(entry)
        request([{**asdict(row), "pages": slots}])
        n, end = len(row.tokens), len(ids)
        observed = (
            result(directory, "picks", (n, min(2048, end)), torch.int32).long(),
            result(directory, "scores", (n, end), torch.float32),
            result(directory, "query", (n, cfg.heads, 128)),
            result(directory, "keys", (end, 128)),
            result(directory, "weights", (n, cfg.heads), torch.float32),
        )
        cache = result(directory, "cache", shape, cache.dtype)
        # Check every untouched physical location, including previously written neighbors.
        untouched = torch.ones(PAGES * PAGE, device="cuda", dtype=torch.bool)
        touched = [slots[pos // PAGE] * PAGE + pos % PAGE for pos in range(start, len(ids))]
        untouched[touched] = False
        protected = untouched.view(PAGES, PAGE)
        torch.testing.assert_close(before[protected], cache[protected],
                                   equal_nan=True, rtol=0, atol=0)
        stored = cache[slots].flatten(0, 1)[:len(ids)]
        if quantized:
            scales = result(directory, "scales", old_scales.shape, torch.float32)
            torch.testing.assert_close(old_scales[protected], scales[protected],
                                       equal_nan=True, rtol=0, atol=0)
            steps = scales[slots].flatten(0, 1)[:len(ids)]
            stored = stored.view(torch.float8_e4m3fn).float() * steps
        torch.testing.assert_close(stored, observed[3].to(stored.dtype), rtol=0, atol=0)
        entry["validation"] = validate(observed, history, row, cfg, weights)
        entry["replay"] = replay(observed[0], row, cfg.tag, slots, guard, export)
        torch.cuda.synchronize()
        event, = driver.complete([row], [PREFILL])
        require(event.token == PREFILL and event.finished == (name != "prefill"), "wrong retirement")
    stats = report["scheduler"] = driver.stats()
    require(stats["hits"] == PREFIX, "wrong shared length")
    require(all(stats[key] == 0 for key in ("waiting", "active", "pinned", "committed")), "leak")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="./sgl")
    parser.add_argument("--guard", help="optional checked DSA row replay executable")
    parser.add_argument("--case", choices=PROFILES)
    parser.add_argument("--worker")
    parser.add_argument("--out", type=Path, default=Path("results/dsa.json"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = args.out.with_suffix(".rows")
    require(rows != args.out, "distinct output paths required")
    report = dict(passed=False, cases={}, seed=SEED, pages=PAGES, page_size=PAGE, budget=2048,
                  scope="TP1 synthetic BF16 projections, native CUDA indexer, FP32 scoring only",
                  guard_requested=bool(args.guard), replay_file=rows.name,
                  torch=torch.__version__, cuda=torch.version.cuda)
    with gpu_report(args.out, report):
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
        report["gpu"] = torch.cuda.get_device_name(0)
        report["sm"] = torch.cuda.get_device_capability(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        with rows.open("w") as export:
            for name in ([args.case] if args.case else DEFAULT):
                cfg = PROFILES[name]
                case = report["cases"][name] = dict(passed=False, config=asdict(cfg), plans=[])
                torch.manual_seed(SEED)
                with closing(Driver(args.binary, PAGES, PAGE, 1, PREFILL)) as driver:
                    hidden, weights = fixtures(cfg)
                    tensors = {"hidden": hidden, **weights}
                    with native_probe(args.worker, name, tensors) as probe:
                        exercise(driver, cfg, case, args.guard, export, probe, hidden, weights)
                case["passed"] = True


if __name__ == "__main__":
    main()
