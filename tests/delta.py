"""Rattle pages + synthetic Qwen3.5 CUDA slice. No model downloads or kernel fallback."""

import argparse
import json
import tempfile
from collections import Counter
from contextlib import closing, nullcontext
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from serving.delta import CHUNK, DT, EPS, LINEAR, PAGE, PAGES, WIDTH, Slice
from serving.driver import Driver

SEED = 20261226
LIMITS = {"logits": .025, "state": .05, "conv": .035, "delta": .06, "gated": .06,
          "key": .035, "value": .035, "context": .06}


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def norm(x):
    return x.float() * (x.float().square().mean(-1, keepdim=True) + EPS).rsqrt()


def sequential(layer, x, count):
    """No cached initial state. FP32 causal convolution and token-by-token delta rule."""
    batch, length = x.shape[:2]
    signal = F.linear(x, layer.qkv).transpose(1, 2)
    windows = F.pad(signal.float(), (3, 0)).unfold(2, 4, 1)
    mixed = F.silu((windows * layer.conv.float()[:, None, :]).sum(-1)).to(DT)
    q, k, v = (part.reshape(batch, length, 16, 128).float()
               for part in mixed.transpose(1, 2).chunk(3, -1))
    q, k = (z * (z.square().sum(-1, keepdim=True) + EPS).rsqrt() for z in (q, k))
    rate = F.softplus(F.linear(x, layer.a).float() + layer.bias)
    decay = (-layer.log_a.exp() * rate).exp()
    beta = F.linear(x, layer.b).sigmoid().float()
    memory = torch.zeros(batch, 16, 128, 128, device="cuda")
    outputs = []
    for t in range(length):
        memory = memory * decay[:, t, :, None, None]
        key = k[:, t, :, :, None]
        error = v[:, t] - (memory * key).sum(-2)
        memory = memory + key * (error * beta[:, t, :, None]).unsqueeze(-2)
        outputs.append((memory * q[:, t, :, :, None]).sum(-2) * (128**-.5))
    delta = torch.stack(outputs, 1).to(DT)
    z = F.linear(x, layer.z).reshape_as(delta)
    gated = (norm(delta) * layer.gamma.float() * F.silu(z.float())).to(DT).flatten(2)
    return F.linear(gated, layer.out), {
        "conv": signal[:, :, -3:], "state": memory,
        "delta": delta[:, -count:], "gated": gated[:, -count:],
    }


def dense(layer, x, count):
    """Explicit partial RoPE and dense causal GQA with no page-table reads."""
    batch, length = x.shape[:2]
    pos = torch.arange(length, device="cuda")
    phase = pos[:, None, None] * (1e7 ** (-torch.arange(32, device="cuda") / 32))

    def rotate(src, gain):
        src = (norm(src) * gain.float()).to(DT).float()
        left, right = src[..., :32], src[..., 32:64]
        return torch.cat((left * phase.cos() - right * phase.sin(),
                          left * phase.sin() + right * phase.cos(), src[..., 64:]), -1).to(DT)

    q, gate = F.linear(x, layer.query_gate).view(batch, length, 8, 512).split(256, -1)
    q = rotate(q, layer.q_gain).transpose(1, 2).float()
    key = rotate(F.linear(x, layer.key).view(batch, length, 2, 256), layer.k_gain)
    value = F.linear(x, layer.value).view(batch, length, 2, 256)
    k, v = (z.transpose(1, 2).repeat_interleave(4, 1).float() for z in (key, value))
    scores = q @ k.mT * 256**-.5
    probs = scores.masked_fill(pos[None, :] > pos[:, None], -torch.inf).softmax(-1)
    ctx = (probs @ v).transpose(1, 2).to(DT)
    return F.linear((ctx * gate.sigmoid()).flatten(2), layer.out), {
        "key": key, "value": value, "context": ctx[:, -count:],
    }


def recompute(model, ids, count):
    x = model.embedding[torch.tensor(ids, device="cuda")]
    values = {}
    for i, layer in enumerate(model.layers):
        compute = sequential if i in LINEAR else dense
        update, data = compute(layer, norm(x).to(DT), count)
        values.update({f"{i}.{name}": val for name, val in data.items()})
        x = x + update
        packed, down = model.ffn[i]
        up, val = (F.linear(norm(x).to(DT), w) for w in packed.chunk(2))
        x = x + F.linear(F.silu(up) * val, down)
    values["logits"] = F.linear(norm(x[:, -1]).to(DT), model.embedding)
    return values


def compare(step, actual, target):
    require(actual.keys() == target.keys(), "incomplete reference")
    step["errors"] = {}
    for name, ref in target.items():
        got = actual[name]
        require(got.is_cuda and got.shape == ref.shape and got.dtype == ref.dtype, f"bad {name}")
        diff = (got.float() - ref.float()).flatten(1)
        relative = diff.norm(dim=1) / ref.float().flatten(1).norm(dim=1)
        limit = LIMITS[name.split(".")[-1]]
        require((relative <= limit).all().item(), f"{name} row errors {relative.tolist()} > {limit}")
        step["errors"][name] = {"row_rel_l2": relative.tolist(), "max_abs": diff.abs().max().item()}
    logits = target["logits"].float()
    chosen = actual["logits"].argmax(-1, keepdim=True)
    step["reference_ids"] = logits.argmax(-1).tolist()
    gap = (logits.amax(-1, keepdim=True) - logits.gather(1, chosen)).amax().item()
    step["max_greedy_gap"] = gap
    require(gap <= 2., f"greedy reference logit gap {gap}")


def trace(prof, report):
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(dest))
        events = json.loads(dest.read_text())["traceEvents"]
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    marks = [i for i, e in enumerate(kernels) if "::spin_kernel(" in e["name"]]
    require(len(marks) == len(report["steps"]) * 2, f"unexpected marker count {len(marks)}")
    for step, start, end in zip(report["steps"], marks[::2], marks[1::2], strict=True):
        calls = Counter((e["name"], tuple(e["args"].get("grid", [])), tuple(e["args"].get("block", [])))
                        for e in kernels[start + 1:end])
        step["kernels"] = [{"name": name, "grid": grid, "block": block, "calls": count}
                           for (name, grid, block), count in calls.items()]
        n, t = len(step["rows"]), step["count"]
        expected = {
            "causal_conv1d": (4, None, None),
            "qkrmsnormkernel": (2, None, None),
            "fused_gdn_gating_kernel": (4, (n * t, 1, 2), (32, 1, 1)),
            "batchprefillwithpagedkvcachekernel": (1, tuple(step["fa2_grid"]), tuple(step["fa2_block"])),
        }
        require(any("rope" in name.lower() or "rotary" in name.lower() for name, _, _ in calls),
                "missing rotary launch")
        if t == 1:
            expected["fused_recurrent_gated_delta_rule_fwd_kernel"] = (4, (1, 16, n * 16), (32, 1, 1))
        else:
            expected["chunk_gated_delta_rule_fwd_kernel_h_blockdim64"] = (4, (4, n * 16, 1), (128, 1, 1))
        step["expected"] = {
            key: {"minimum": minimum, "grid": grid, "block": block}
            for key, (minimum, grid, block) in expected.items()
        }
        for key, (minimum, grid, block) in expected.items():
            matched = [(g, b, c) for (name, g, b), c in calls.items() if key in name.lower()]
            require(sum(c for _, _, c in matched) >= minimum, f"missing {key} launches")
            require(all(g and b for g, b, _ in matched), f"missing {key} geometry")
            if grid:
                require(all(g == grid and b == block for g, b, _ in matched),
                        f"{key} expected {(grid, block)}, observed {matched}")


def identity(tokens, pages):
    return tuple(tokens), tuple(pages[:(len(tokens) + PAGE - 1) // PAGE])


def exercise(driver, model, report, guard=None):
    saved, deferred = {}, []
    kv = model.layers[3].kv
    ticket = 0

    def wave(label, prompts, prefix):
        nonlocal ticket
        hit = len(prefix) * PAGE
        history = {rid: prompt[:hit] for rid, prompt in prompts.items()}
        for rid, prompt in prompts.items():
            require(driver.lookup(prompt) == hit, "wrong scheduler prefix")
            require(driver.submit(rid, prompt, 3), "admission failed")
        prefill = (len(next(iter(prompts.values()))) - hit + CHUNK - 1) // CHUNK
        last = {}
        for index in range(prefill + 2):
            rows = driver.plan()
            require([r.rid for r in rows] == list(prompts), "unexpected scheduler rows")
            start, count = rows[0].start, len(rows[0].tokens)
            previous, writable, seen = [], set(), set()
            for row in rows:
                ticket += 1
                rid = row.rid
                ids = history[rid]
                expected = prompts[rid][start:start + CHUNK] if index < prefill else [last[rid]]
                require(len(ids) == row.start == start and row.ticket == ticket and
                        len(row.tokens) == count and expected == row.tokens, "stale or wrong plan")
                require(row.pages[:len(prefix)] == prefix, "remapped joint prefix")
                require(len(set(row.pages)) == len(row.pages) == (start + count + PAGE - 1) // PAGE
                        and min(row.pages) >= 0 and max(row.pages) < PAGES, "unsafe page map")
                writes = set(row.pages[start // PAGE:])
                require(not (writable.intersection(row.pages) or seen.intersection(writes)), "write alias")
                seen.update(row.pages)
                writable.update(writes)
                if label == "fork":
                    require(any(b != a + 1 for a, b in zip(row.pages, row.pages[1:])), "contiguous fork")
                if start and guard is not None and start % PAGE == 0:
                    prompt = ids + row.tokens
                    if label == "append" and index == 0:
                        guard.check_stale(row, prompt)
                    restored = guard.restore(row, prompt)
                    require(restored is saved[identity(ids, row.pages)], "wrong guarded checkpoint")
                    previous.append(restored)
                elif start:
                    previous.append(saved[identity(ids, row.pages)])
                ids.extend(expected)
            if label == "fork" and index == 0:
                require(previous[0] is previous[1], "fork did not share a checkpoint")
            step = {"wave": label, "rows": [asdict(r) for r in rows], "count": count, "start": start}
            report["steps"].append(step)
            before = kv.clone()
            snapshot = [[tuple(v.clone() for v in pair) for pair in ckpt.values()] for ckpt in previous]
            torch.cuda.synchronize()
            torch.cuda._sleep(1)
            values = model.run(rows, previous)
            torch.cuda._sleep(1)
            torch.cuda.synchronize()
            step["tensors"] = {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                               for name, value in values.items()}
            plan = model.layers[3].attention._plan_info
            require(len(plan) == 15, "unrecognized FlashInfer 0.5.3 plan")
            step["fa2_grid"] = [int(plan[0]), 1, 2]
            step["fa2_block"] = [32, 4, 1] if int(plan[3]) > 16 else [32, 1, 4]
            unchanged = torch.ones(PAGES, PAGE, dtype=torch.bool, device="cuda")
            for row in rows:
                for p in range(start, start + count):
                    unchanged[row.pages[p // PAGE], p % PAGE] = False
            torch.testing.assert_close(kv[:, unchanged], before[:, unchanged], rtol=0, atol=0, equal_nan=True)
            for ckpt, old in zip(previous, snapshot, strict=True):
                for pair, prior in zip(ckpt.values(), old, strict=True):
                    require(all(torch.equal(a, b) for a, b in zip(pair, prior, strict=True)),
                            "checkpoint modified in place")
            if len(rows) == 2:
                for i in LINEAR:
                    require(not torch.equal(*values[f"{i}.state"].unbind()), "identical fork states")
                    require(not torch.equal(*values[f"{i}.conv"].unbind()), "identical fork history")
            step["ids"] = values["logits"].argmax(-1).tolist()
            deferred.append((step, values, [history[r.rid].copy() for r in rows]))
            torch.cuda.synchronize()
            events = driver.complete(rows, step["ids"])
            for j, (row, event) in enumerate(zip(rows, events, strict=True)):
                last[row.rid] = step["ids"][j]
                require(event.token == (None if index < prefill - 1 else last[row.rid])
                        and event.finished == (index == prefill + 1), "unexpected output decision")
                checkpoint = {
                    i: (values[f"{i}.conv"][j], values[f"{i}.state"][j]) for i in LINEAR
                }
                ids = history[row.rid]
                saved[identity(ids, row.pages)] = checkpoint
                if guard is not None and len(ids) % PAGE == 0:
                    guard.seal(row, ids, checkpoint)
        return history, rows

    history, first = wave("cold", {1: list(range(158))}, [])
    wave("append", {2: history[1] + list(range(900, 909))}, first[0].pages)
    prefix = list(range(CHUNK))
    wave("fork", {3: prefix + list(range(500, 519)), 4: prefix + list(range(700, 719))},
         first[0].pages[:CHUNK // PAGE])
    report["scheduler"] = stats = driver.stats()
    require(stats["hits"] == 160 + 2 * CHUNK, "incorrect hit accounting")
    require(all(stats[k] == 0 for k in ("active", "waiting", "pinned", "committed")), "undrained")
    if guard is not None:
        checks = [r for r in report["joint_guard"] if r["op"] == "check"]
        require([r["accepted"] for r in checks] == [1, 0, 4, 1, 1], "unexpected guard decisions")
    return deferred


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="./sgl")
    parser.add_argument("--guard", help="joint recovery executable with --guard support")
    parser.add_argument("--out", type=Path, default=Path("results/delta.json"))
    args = parser.parse_args()
    report = {"passed": False, "seed": SEED, "steps": [], "thresholds": LIMITS,
              "config": "Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17",
              "scope": "synthetic BF16 TP1, linear x3/full/linear, text only, no MTP",
              "width": WIDTH, "page": PAGE, "chunk": CHUNK, "cuda": torch.version.cuda,
              "torch": torch.__version__}
    try:
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA required")
        from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", tp_size=1))
        report["gpu"] = torch.cuda.get_device_name()
        report["capability"] = torch.cuda.get_device_capability()
        report["packages"] = {p: version(p) for p in ("sglang", "triton", "flashinfer-python", "sgl-kernel")}
        require(report["packages"]["flashinfer-python"].split("+")[0] == "0.5.3", "wrong FA2 version")
        torch.manual_seed(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        context = nullcontext()
        if args.guard is not None:
            from tests.delta_guard import Guard

            report["joint_guard"] = []
            context = closing(Guard(args.guard, PAGE, report["joint_guard"]))
        with context as guard, closing(Driver(args.binary, PAGES, PAGE, 2, CHUNK)) as driver:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                model = Slice()
                deferred = exercise(driver, model, report, guard)
            trace(prof, report)
            # Keep the slow independent oracle outside the profiler and all launch evidence.
            for step, values, ids in deferred:
                compare(step, values, recompute(model, ids, step["count"]))
                torch.cuda.synchronize()
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
