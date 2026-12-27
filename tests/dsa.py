"""Synthetic TP1 sparse indexer on CUDA. Requires the checked scheduler and CUPTI."""

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from serving.driver import Driver
from serving.dsa import Indexer, PROFILES

SEED, PAGES, PAGE, PREFIX = 20261226, 41, 64, 2176
PREFILL = PREFIX + 1
DEFAULT = ("deepseek-v3.2", "glm-5", "glm-5.2")
OPS = {"q_a": "linear", "q_b": "linear", "k": "linear", "weight": "linear",
       "rope": "cos", "encode": "amax", "store": "index_copy_", "gather": "index_select",
       "dots": "mm", "reduce": "bmm", "mask": "masked_fill_", "topk": "topk"}


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def launches(prof, quantized):
    """Link CUDA activities to the CPU operator inside each named forward span."""
    with tempfile.TemporaryDirectory() as directory:
        trace = Path(directory) / "dsa.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    require(kernels, "missing CUDA trace, requires CUPTI")

    def enclosed(child, parent):
        return (child.get("tid") == parent["tid"] and parent["ts"] <= child["ts"]
                <= parent["ts"] + parent["dur"])

    observed = {}
    for stage, op in OPS.items():
        if stage == "encode" and not quantized:
            continue
        spans = [e for e in events if e.get("cat") == "user_annotation"
                 and e.get("name") == "dsa/" + stage and "dur" in e]
        require(len(spans) == 1, f"{stage} annotation missing or repeated")
        calls = [e for e in events if e.get("cat") == "cpu_op" and e["name"] == "aten::" + op
                 and enclosed(e, spans[0])]
        require(calls, f"{stage} missing aten::{op}")
        contained = [e for e in events if e.get("cat") in ("cpu_op", "cuda_runtime", "cuda_driver")
                     and any(enclosed(e, call) for call in calls)]
        correlations = {e["args"]["correlation"] for e in contained
                        if e.get("args", {}).get("correlation", 0) > 0}
        external = {e["args"]["External id"] for e in contained
                    if e.get("args", {}).get("External id", 0) > 0}
        selected = [e for e in kernels if e["args"].get("correlation") in correlations
                    or e["args"].get("External id") in external]
        require(selected, f"{stage} has no correlated GPU kernel")
        if stage == "topk":
            require(any(any(part in e["name"].lower() for part in ("topk", "sort", "radix"))
                        for e in selected), "missing CUDA selection kernel")
        records = []
        for e in selected:
            geo = {k: e["args"].get(k) for k in ("grid", "block")}
            require(all(v and len(v) == 3 and min(v) > 0 for v in geo.values()),
                    f"missing launch geometry for {stage}")
            records.append(dict(name=e["name"], **geo))
        observed[stage] = dict(op=op, inputs=calls[0].get("args", {}).get("Input Dims"),
                               kernels=records)
    return observed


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


def validate(result, history, row, cfg, weights):
    selection, scores, q, keys, heads = result
    require(all(t.is_cuda for t in (selection.logical, scores, q, keys, heads)), "CPU fallback")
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
    choices, matrix = selection.logical.cpu(), scores.cpu()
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
    picks = selection.logical[long_rows]
    min_taken = visible.gather(1, picks).amin(1)
    max_missed = visible.scatter(1, picks, -torch.inf).amax(1)
    inversion = (max_missed - min_taken).max().item()
    require(inversion <= 2 * score_error + 1e-12, f"FP64 selection inversion {inversion}")
    require((choices[-1] >= 2048).any().item(), "selection never reaches beyond dense prefix")
    return dict(relative_l2=errors, max_abs_score_error=score_error,
                max_fp64_cutoff_inversion=inversion, sparse_rows=int(long_rows.sum().item()),
                fp64_cutoff_ties_or_inversions=int((min_taken <= max_missed).sum().item()),
                exact_cpu_sort_rows=len(choices))


def check_reuse(selection, row, model):
    identity = (model, row.rid, row.ticket, row.start, row.start + len(row.tokens))
    allowed = [2, 3, 4, 5] if model in (4, 5) else [2]
    for layer in allowed:
        require(selection.consume(*identity, layer) is selection.logical, "selection copied")
    bad = [(*identity, layer) for layer in [1, 3, 4, 5, 6, 78] if layer not in allowed]
    for i in range(len(identity)):
        changed = list(identity)
        changed[i] += 1
        bad.append((*changed, 2))
    bad.append((*identity, 2, True))
    for args in bad:
        try:
            selection.consume(*args)
        except ValueError:
            continue
        raise AssertionError(f"accepted stale or incorrect producer {args}")
    return dict(accepted_layers=allowed, rejected=len(bad))


def replay(selection, row, model, slots, guard, export):
    # Last sparse row of each actual scheduler operation, with all selected ranks.
    end = row.start + len(row.tokens)
    consumer = 5 if model >= 4 else 2
    # Check the producer against the live plan before exporting the common stamp.
    logical = selection.consume(model, row.rid, row.ticket, row.start, end, consumer)
    picks = logical[-1].cpu().tolist()
    require(len(picks) == 2048 and min(picks) >= 0 and len(set(picks)) == 2048, "bad sparse row")
    words = [selection.model, selection.lineage, selection.ticket, selection.start, end,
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


def exercise(driver, cfg, report, guard, export):
    hidden, weights = fixtures(cfg)
    worker = Indexer(cfg, weights, PAGES)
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
        before = worker.cache.clone()
        scales = worker.scales.clone() if cfg.tag == 1 else None
        history = hidden[ids]
        entry = dict(operation=name, ticket=row.ticket, rid=rid, start=start, q=len(row.tokens),
                     k=len(ids), pages=row.pages, physical=slots)
        report["plans"].append(entry)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            result = worker.forward(row, history[start:], slots)
            torch.cuda.synchronize()
        entry["launches"] = launches(prof, cfg.tag == 1)
        # Check every untouched physical location, including previously written neighbors.
        untouched = torch.ones(PAGES * PAGE, device="cuda", dtype=torch.bool)
        touched = [slots[pos // PAGE] * PAGE + pos % PAGE for pos in range(start, len(ids))]
        untouched[touched] = False
        protected = untouched.view(PAGES, PAGE)
        torch.testing.assert_close(before[protected], worker.cache[protected],
                                   equal_nan=True, rtol=0, atol=0)
        stored = worker.cache[slots].flatten(0, 1)[:len(ids)]
        if scales is not None:
            torch.testing.assert_close(scales[protected], worker.scales[protected],
                                       equal_nan=True, rtol=0, atol=0)
            steps = worker.scales[slots].flatten(0, 1)[:len(ids)]
            stored = stored.view(torch.float8_e4m3fn).float() * steps
        torch.testing.assert_close(stored, result[3], rtol=0, atol=0)
        entry["validation"] = validate(result, history, row, cfg, weights)
        entry["reuse"] = check_reuse(result[0], row, cfg.tag)
        entry["replay"] = replay(result[0], row, cfg.tag, slots, guard, export)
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
    parser.add_argument("--out", type=Path, default=Path("results/dsa.json"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = args.out.with_suffix(".rows")
    require(rows != args.out, "distinct output paths required")
    report = dict(passed=False, cases={}, seed=SEED, pages=PAGES, page_size=PAGE, budget=2048,
                  scope="TP1 synthetic BF16 projections, PyTorch CUDA reference, FP32 scoring only",
                  guard_requested=bool(args.guard), replay_file=rows.name,
                  torch=torch.__version__, cuda=torch.version.cuda)
    try:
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
                    exercise(driver, cfg, case, args.guard, export)
                case["passed"] = True
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
