"""Synthetic Qwen3.5 slice on the native executor, compared with full recomputation."""

import argparse
from contextlib import closing, nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from tests.delta_guard import Guard
from tests.fixtures.driver import Driver
from tests.gpu_checks import gpu_report, require
from tests.gqa import CHUNK, PAGE, check_cache, identity, native_probe, probe_batch

MODEL = "Qwen/Qwen3.5-0.8B"
DT, EPS = torch.bfloat16, 1e-6
WIDTH, FFN, VOCAB = 1024, 3584, 248320
PAGES = 40
LINEAR = (0, 1, 2, 4)
SEED = 20261226
LIMITS = {"logits": .025, "state": .05, "conv": .035, "delta": .06, "gated": .06,
          "key": .035, "value": .035, "context": .06}


def sample(*shape, scale=1., center=0.):
    return torch.randn(*shape, device="cuda", dtype=DT).mul_(scale).add_(center)


def matrix(out, width=WIDTH, scale=1.):
    return sample(out, width, scale=scale * width**-0.5)


def fixtures():
    def delta_weights():
        return SimpleNamespace(
            qkv=matrix(6144), z=matrix(2048), a=matrix(16), b=matrix(16),
            conv=sample(6144, 4, scale=.5), log_a=torch.linspace(-2., -.25, 16, device="cuda"),
            bias=torch.linspace(-3., -1., 16, device="cuda"),
            gamma=sample(128, center=1., scale=.05), out=matrix(WIDTH, 2048, .1),
        )

    def full_weights():
        return SimpleNamespace(
            query_gate=matrix(4096), key=matrix(512), value=matrix(512),
            q_gain=sample(256, center=1., scale=.05), k_gain=sample(256, center=1., scale=.05),
            out=matrix(WIDTH, 2048, .1),
        )

    return SimpleNamespace(
        embedding=sample(VOCAB, WIDTH, scale=.5),
        layers=[delta_weights() if i in LINEAR else full_weights() for i in range(5)],
        ffn=[(matrix(2 * FFN), matrix(WIDTH, FFN, .1)) for _ in range(5)],
    )


def tensors(model):
    yield "embedding", model.embedding
    full = model.layers[3]
    yield "qkv", torch.cat((full.query_gate, full.key, full.value))
    yield "out", full.out
    yield "q_norm", full.q_gain
    yield "k_norm", full.k_gain
    for i, layer in enumerate(model.layers):
        if i in LINEAR:
            for key, tensor in vars(layer).items():
                yield f"{i}.{key}", tensor
        yield f"{i}.up", model.ffn[i][0]
        yield f"{i}.down", model.ffn[i][1]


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


def exercise(driver, proc, model, report, guard=None):
    saved, tickets = {}, {}
    cache_shape = (2, PAGES, PAGE, 2, 256)
    kv = model.embedding.new_full(cache_shape, torch.nan)
    ticket = 0

    def wave(label, prompts, prefix):
        nonlocal ticket, kv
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
                    key = identity(ids, row.pages)
                    require(restored is saved[key] and guard.receipts[-1]["accepted"] == tickets[key],
                            "guard and native checkpoint generation disagree")
                    previous.append(restored)
                elif start:
                    previous.append(saved[identity(ids, row.pages)])
                ids.extend(expected)
            if label == "fork" and index == 0:
                require(previous[0] is previous[1], "fork did not share a checkpoint")
            step = {"wave": label, "rows": [asdict(r) for r in rows], "count": count, "start": start}
            report["steps"].append(step)
            batch = len(rows)
            shapes = {"cache": cache_shape, "context": (batch, count, 8, 256),
                      "logits": (batch, VOCAB)}
            for i in LINEAR:
                shapes.update({
                    f"{i}.conv": (batch, 6144, 3), f"{i}.state": (batch, 16, 128, 128),
                    f"{i}.delta": (batch, count, 16, 128), f"{i}.gated": (batch, count, 2048),
                })
            predictions, values = probe_batch(proc, rows, history, tickets, shapes)
            current = values.pop("cache")
            check_cache(rows, kv, current)
            kv = current
            pages = [r.pages for r in rows]
            keys, vals = kv[:, pages].flatten(2, 3)[:, :, :start + count]
            values["3.context"] = values.pop("context")
            values.update({"3.key": keys, "3.value": vals})
            step["tensors"] = {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                               for name, value in values.items()}
            require(predictions == values["logits"].argmax(-1).tolist(), "bad native greedy IDs")
            step["ids"] = predictions
            compare(step, values, recompute(model, [history[r.rid] for r in rows], count))
            if len(rows) == 2:
                for i in LINEAR:
                    require(not torch.equal(*values[f"{i}.state"].unbind()), "identical fork states")
                    require(not torch.equal(*values[f"{i}.conv"].unbind()), "identical fork history")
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


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="./sgl")
    parser.add_argument("--executor")
    parser.add_argument("--guard", help="joint recovery executable with --guard support")
    parser.add_argument("--out", type=Path, default=Path("results/delta.json"))
    args = parser.parse_args()
    report = {"passed": False, "seed": SEED, "steps": [], "thresholds": LIMITS,
              "config": f"{MODEL}@2fc06364715b967f1860aea9cf38778875588b17",
              "scope": "synthetic BF16 TP1, linear x3/full/linear, text only, no MTP",
              "width": WIDTH, "page": PAGE, "chunk": CHUNK, "cuda": torch.version.cuda,
              "backend": "sgl-executor --probe linear", "torch": torch.__version__}
    with gpu_report(args.out, report):
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA required")
        report["gpu"] = torch.cuda.get_device_name()
        report["capability"] = torch.cuda.get_device_capability()
        torch.manual_seed(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = fixtures()
        context = nullcontext()
        if args.guard is not None:
            report["joint_guard"] = []
            context = closing(Guard(args.guard, PAGE, report["joint_guard"]))
        with context as guard, native_probe(args.executor, MODEL, tensors(model)) as proc, \
                closing(Driver(args.binary, PAGES, PAGE, 2, CHUNK)) as driver:
            exercise(driver, proc, model, report, guard)


if __name__ == "__main__":
    main()
