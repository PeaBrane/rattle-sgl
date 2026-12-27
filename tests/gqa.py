"""Production-width synthetic attention blocks, FA2 execution and Rattle-owned pages."""

import argparse
import json
import tempfile
from contextlib import closing
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from serving.driver import Driver, Row
from serving.gqa import DTYPE, HEAD_DIM, Geometry, PagedGQA, Weights

PAGES, PAGE, CHUNK, SEED = 32, 16, 128, 20261226
MAX_ERROR = 0.025
MODELS = {
    "Qwen/Qwen3-30B-A3B": ("ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
                           Geometry(2048, 32, 4, "per_head", 128, 1e6, 1e-6, 40960)),
    "Qwen/Qwen3-235B-A22B": ("8efa61729e24bd65b1d152b5ab5409052aa80e65",
                             Geometry(4096, 64, 4, "per_head", 128, 1e6, 1e-6, 40960)),
    "MiniMaxAI/MiniMax-M2.5": ("36f171c15db66576b4b40a4011eb77fe9ac770c2",
                               Geometry(3072, 48, 8, "per_layer", 64, 5e6, 1e-6, 196608)),
    "zai-org/GLM-4.7": ("602d01efcdd332c5238ca4bcede555defbe83eb7",
                        Geometry(5120, 96, 8, "per_head", 64, 1e6, 1e-5, 202752, True)),
}


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def check_config(name, cfg):
    # Fields extracted directly from the four config.json revisions above.
    raw = json.loads(Path(__file__).with_name("gqa_configs.json").read_text())[name.split("/")[-1]]
    head = raw["head_dim"]
    rotary = raw.get("rotary_dim", head * raw.get("partial_rotary_factor", 1))
    require(head == HEAD_DIM and raw.get("use_qk_norm", True), "unexpected QK layout")
    expected = Geometry(raw["hidden_size"], raw["num_attention_heads"], raw["num_key_value_heads"],
                        raw.get("qk_norm_type", "per_head"), rotary, raw["rope_theta"],
                        raw["rms_norm_eps"], raw["max_position_embeddings"], raw.get("attention_bias", False))
    require(cfg == expected, f"geometry drift for {name}")


def fixtures(cfg):
    def sample(*sizes, scale=1., offset=0.):
        return torch.randn(*sizes, device="cuda").mul_(scale).add_(offset).to(DTYPE)

    q, k = cfg.heads * 128, cfg.kv_heads * 128
    nq, nk = (q, k) if cfg.qk_norm == "per_layer" else (128, 128)
    inputs = sample(512, cfg.hidden)
    weights = Weights(
        sample(q + 2 * k, cfg.hidden, scale=cfg.hidden**-0.5),
        sample(cfg.hidden, q, scale=q**-0.5),
        sample(nq, scale=0.15, offset=1.), sample(nk, scale=0.15, offset=1.),
        sample(q + 2 * k, scale=0.25) if cfg.qkv_bias else None,
    )
    # A near-zero first row makes the epsilon visible in the cached keys.
    inputs[0].mul_(0.001)
    if weights.bias is not None:
        weights.bias[:q + k].mul_(0.001)
    return inputs, weights


def dense(cfg, weights, history, count):
    """Unpaged FP32 oracle. Separate projections and explicit split-half RoPE."""
    n = len(history)
    positions = torch.arange(n, device=history.device)
    freqs = cfg.theta ** (-torch.arange(0, cfg.rotary_dim, 2, device=history.device) / cfg.rotary_dim)
    angles = positions[:, None, None] * freqs
    sizes = [cfg.heads * 128, cfg.kv_heads * 128, cfg.kv_heads * 128]
    bias = weights.bias.float().split(sizes) if weights.bias is not None else [None] * 3
    q, k, v = [F.linear(history.float(), w.float(), b)
               for w, b in zip(weights.qkv.split(sizes), bias, strict=True)]

    def normalize_rotate(x, gain):
        x = x.reshape(n, -1, 128)
        axes = (-2, -1) if cfg.qk_norm == "per_layer" else (-1,)
        x = x * torch.rsqrt(x.square().mean(axes, keepdim=True) + cfg.eps)
        x = x * gain.float().view(-1, 128)
        a, b = x[..., :cfg.rotary_dim].chunk(2, -1)
        return torch.cat((a * angles.cos() - b * angles.sin(),
                          b * angles.cos() + a * angles.sin(), x[..., cfg.rotary_dim:]), -1)

    q = normalize_rotate(q, weights.q_norm)[-count:]
    k = normalize_rotate(k, weights.k_norm)
    v = v.reshape(n, -1, 128)
    repeats = cfg.heads // cfg.kv_heads
    scores = torch.einsum("thd,shd->ths", q, k.repeat_interleave(repeats, dim=1)) * 128**-0.5
    future = positions[None, None, :] > positions[-count:, None, None]
    probs = scores.masked_fill(future, -torch.inf).softmax(-1)
    context = torch.einsum("ths,shd->thd", probs, v.repeat_interleave(repeats, dim=1))
    return F.linear(context.flatten(1), weights.out.float()), context, k, v


def compare(name, actual, expected):
    require(actual.is_cuda and actual.dtype == DTYPE and actual.shape == expected.shape,
            f"wrong {name} device, dtype or shape")
    diff = actual.float() - expected
    rel = diff.flatten(1).norm(dim=1) / expected.flatten(1).norm(dim=1)
    worst = rel.max().item()
    require(worst <= MAX_ERROR, f"{name} max row relative L2 {worst} > {MAX_ERROR}")
    return {"max_row_rel_l2": worst, "max_abs": diff.abs().max().item()}


def trace(prof, report):
    with tempfile.TemporaryDirectory() as directory:
        dest = Path(directory) / "trace.json"
        prof.export_chrome_trace(str(dest))
        events = json.loads(dest.read_text())["traceEvents"]
    # GPU-side delimiters keep the reference and setup launches out of each forward.
    # Never assign a partial range to a different step if any delimiter was dropped.
    gpu = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    marks = [i for i, e in enumerate(gpu) if "::spin_kernel(" in e["name"]]
    steps = [s for run in report["runs"] for s in run["steps"]]
    report["trace"] = {"sessions": 1, "gpu_markers": len(marks), "kernels": len(gpu)}
    require(len(marks) == 2 * len(steps), f"got {len(marks)} GPU markers for {len(steps)} steps")
    for step, start, end in zip(steps, marks[::2], marks[1::2], strict=True):
        step["kernels"] = [
            {"name": e["name"], "grid": e["args"].get("grid"), "block": e["args"].get("block")}
            for e in gpu[start + 1:end]
        ]
    for run in report["runs"]:
        for step in run["steps"]:
            check_launches(run["geometry"]["qk_norm"], step)
        run["passed"] = True


def check_launches(qk_norm, step):
    kernels = step["kernels"]
    attention = [e for e in kernels if "BatchPrefillWithPagedKVCacheKernel" in e["name"]]
    require(len(attention) == 1, f"expected one paged FA2 kernel, got {len(attention)}")
    require(all(attention[0][k] == v for k, v in step["expected_fa2"].items()),
            "paged FA2 launch differs from planned geometry")
    norm = "QKRMSNormKernel" if qk_norm == "per_head" else "RMSNormKernel"
    require(sum(f"::{norm}" in e["name"] for e in kernels) == 2, f"missing two {norm} launches")
    require(any("rope" in e["name"].lower() or "rotary" in e["name"].lower() for e in kernels),
            "missing rotary kernel")


def execute(layer, inputs, rows, histories, step):
    ids = [token for row in rows for token in row.tokens]
    hidden = inputs[ids]
    before = layer.cache.clone()
    unchanged = torch.ones(PAGES, PAGE, dtype=torch.bool, device="cuda")
    torch.cuda.synchronize()
    torch.cuda._sleep(1)
    output, ctx = layer.forward(rows, hidden)
    torch.cuda._sleep(1)
    torch.cuda.synchronize()
    # FlashInfer v0.5.3 PrefillPlanInfo::ToVector and BatchPrefillWithPagedKVCacheDispatched.
    plan = layer.attention._plan_info
    require(len(plan) == 15, "unrecognized FA2 plan")
    step["expected_fa2"] = {
        "grid": [int(plan[0]), 1, layer.cfg.kv_heads],
        "block": [32, 4, 1] if int(plan[3]) > 16 else [32, 1, 4],
    }
    offset, results = 0, []
    step["errors"] = []
    for row in rows:
        history, count = histories[row.rid], len(row.tokens)
        ref, ref_ctx, k, v = dense(layer.cfg, layer.weights, inputs[history], count)
        end = offset + count
        # Read each logical page independently of the kernel's slot calculation.
        keys, values = layer.cache[:, row.pages].flatten(1, 2)[:, :len(history)]
        step["errors"].append({
            "out": compare("output", output[offset:end], ref),
            "context": compare("attention", ctx[offset:end], ref_ctx),
            "keys": compare("keys", keys, k), "values": compare("values", values, v),
        })
        for p in range(row.start, len(history)):
            unchanged[row.pages[p // PAGE], p % PAGE] = False
        # Proxy tokens exercise the real scheduler without an LM head.
        results.append(256 + int(output[end - 1, :256].argmax()))
        offset = end
    torch.testing.assert_close(layer.cache[:, unchanged], before[:, unchanged],
                               rtol=0, atol=0, equal_nan=True)
    torch.cuda.synchronize()
    return results


def exercise(driver, cfg, report):
    inputs, weights = fixtures(cfg)
    layer = PagedGQA(cfg, weights, PAGES, PAGE)
    layer.cache.fill_(torch.nan)
    alias = [Row(1, 1, 0, [0], [1]), Row(2, 2, 0, [0], [2])]
    try:
        layer.forward(alias, inputs[:2])
    except ValueError as exc:
        require("aliased writable" in str(exc), f"unexpected rejection {exc}")
    else:
        raise AssertionError("accepted shared writable GQA page")
    require(layer.cache.isnan().all().item(), "page write before alias rejection")
    ticket = 0

    def wave(label, prompts, prefix_pages):
        nonlocal ticket
        hit = len(prefix_pages) * PAGE
        history = {rid: prompt[:hit] for rid, prompt in prompts.items()}
        for rid, prompt in prompts.items():
            require(driver.lookup(prompt) == hit, "unexpected prefix length")
            require(driver.submit(rid, prompt, 3), "admission rejected")
        prefill = max((len(p) - hit + CHUNK - 1) // CHUNK for p in prompts.values())
        last = {}
        for index in range(prefill + 2):
            rows = driver.plan()
            require([r.rid for r in rows] == list(prompts), "unexpected batch")
            for row in rows:
                rid, start = row.rid, len(history[row.rid])
                expected = prompts[rid][start:start + CHUNK] if index < prefill else [last[rid]]
                ticket += 1
                require(row.ticket == ticket and row.start == start and row.tokens == expected,
                        "input or ticket mismatch")
                require(row.pages[:len(prefix_pages)] == prefix_pages, "prefix remapped")
                if len(rows) > 1:
                    require(any(b != a + 1 for a, b in zip(row.pages, row.pages[1:])),
                            "expected a discontiguous prefix fork")
                history[rid].extend(expected)
            step = {"wave": label, "phase": "prefill" if index < prefill else "decode",
                    "rows": [asdict(r) for r in rows]}
            report["steps"].append(step)
            tokens = execute(layer, inputs, rows, history, step)
            step["proxy_ids"] = tokens
            for event, token in zip(driver.complete(rows, tokens), tokens, strict=True):
                require(event.token == (None if index < prefill - 1 else token), "wrong publication")
                require(event.finished == (index == prefill + 1), "wrong retirement")
                last[event.rid] = token
        return history, rows

    prefix = list(range(CHUNK))
    histories, cold = wave("cold", {1: list(range(158))}, [])
    # The last page includes two KV slots filled during decode.
    _, resumed = wave("resume", {2: histories[1] + [229, 230]}, cold[0].pages)
    layer.cache[:, resumed[0].pages[-1]].fill_(torch.nan)
    wave("fork", {3: prefix + list(range(160, 179)), 4: prefix + list(range(192, 223))},
         cold[0].pages[:CHUNK // PAGE])
    report["scheduler"] = stats = driver.stats()
    require(stats["hits"] == 160 + 2 * CHUNK, "wrong prefix accounting")
    require(all(stats[k] == 0 for k in ("active", "waiting", "pinned", "committed")),
            "scheduler did not drain")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="./sgl")
    parser.add_argument("--out", type=Path, default=Path("results/gqa.json"))
    parser.add_argument("--model", choices=MODELS, action="append")
    args = parser.parse_args()
    report = {
        "passed": False, "seed": SEED, "torch": torch.__version__, "cuda": torch.version.cuda,
        "flashinfer": version("flashinfer-python"), "backend": "fa2", "runs": [],
        "scope": "One synthetic TP1 BF16 attention block per geometry. Proxy IDs. No FP8 or LM.",
        "head_dim": HEAD_DIM, "pages": PAGES, "page_size": PAGE, "chunk": CHUNK,
        "max_row_rel_l2": MAX_ERROR,
    }
    try:
        require(HEAD_DIM == 128 and DTYPE == torch.bfloat16, "unexpected attention geometry")
        require(report["flashinfer"].split("+")[0] == "0.5.3", "requires FlashInfer 0.5.3")
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
        report["gpu"] = torch.cuda.get_device_name()
        report["capability"] = torch.cuda.get_device_capability()
        torch.backends.cuda.matmul.allow_tf32 = False
        # Reopening Kineto per step can silently lose early GPU events (pytorch/pytorch#192021).
        # Start before fixture allocation so no measured forward straddles the capture edge.
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for name in args.model or MODELS:
                revision, cfg = MODELS[name]
                check_config(name, cfg)
                torch.manual_seed(SEED)
                run = {"name": name, "revision": revision, "geometry": asdict(cfg), "steps": []}
                report["runs"].append(run)
                with closing(Driver(args.binary, PAGES, PAGE, 2, CHUNK)) as driver:
                    exercise(driver, cfg, run)
        trace(prof, report)
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
