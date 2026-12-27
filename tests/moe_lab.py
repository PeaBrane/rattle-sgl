"""Seeded one-block TP2 test using the scheduler and ranks binaries. No model downloads."""

import json
import math
import os
import sys
from contextlib import ExitStack
from dataclasses import asdict
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist
from torch.profiler import ProfilerActivity, profile

from protocols.ranks.adapter import Leader
from serving.driver import Driver
from serving.ranks import Collective, Team
from tests.ranks import launches, require

SEED = 20261226
BF = torch.bfloat16


def cases():
    from serving.moe import Layout

    return {
        "nemotron": Layout(2688, 1856, 128, 6, "relu2", "sigmoid", correction=True,
                            scale=2.5, shared=3712),
        "qwen3": Layout(2048, 768, 128, 8),
        "qwen3_next": Layout(2048, 512, 512, 10, shared=512, shared_gate=True),
        "v3_dense_bf16": Layout(7168, 18432),
        "v3_moe_bf16": Layout(7168, 2048, 256, 8, score="sigmoid", groups=8, keep=4,
                              correction=True, scale=2.5, shared=2048),
        "policy_probe": Layout(2048, 768, 128, 8, groups=4, keep=2, renorm=False, scale=1.5),
    }


def noise(seed, rows, cols):
    rng = torch.Generator(device="cuda").manual_seed(SEED + seed)
    return torch.randn(rows, cols, device="cuda", dtype=BF, generator=rng)


def matrices(cfg, inner, index):
    # Recreate one full expert at a time. Even V3 needs only the local bank resident.
    fields = 2 if cfg.activation == "swiglu" else 1
    up = noise(index * 2, fields * inner, cfg.width).mul_(cfg.width**-0.5)
    down = noise(index * 2 + 1, cfg.width, inner).mul_(inner**-0.5)
    return up, down


def build(cfg, rank):
    from serving.moe import TP2FeedForward

    def shard(inner, index):
        up, down = matrices(cfg, inner, index)
        local = torch.cat([field.chunk(2)[rank] for field in up.split(inner)])
        return local, down.chunk(2, dim=1)[rank].contiguous()

    if not cfg.experts:
        return TP2FeedForward(cfg, *shard(cfg.inner, 0))
    n = cfg.inner if cfg.activation == "swiglu" else cfg.inner // 2
    up = torch.empty(cfg.experts, n, cfg.width, device="cuda", dtype=BF)
    down = torch.empty(cfg.experts, cfg.width, cfg.inner // 2, device="cuda", dtype=BF)
    for i in range(cfg.experts):
        a, b = shard(cfg.inner, i)
        up[i].copy_(a)
        down[i].copy_(b)
    router = torch.eye(cfg.experts, cfg.width, device="cuda", dtype=BF)
    bias = None
    if cfg.correction:
        bias = torch.zeros(cfg.experts, device="cuda", dtype=torch.float32)
        bias[2] = 0.48
    shared = shard(cfg.shared, cfg.experts) if cfg.shared else (None, None)
    gate = noise(2000, 1, cfg.width).mul_(cfg.width**-0.5) if cfg.shared_gate else None
    return TP2FeedForward(cfg, up, down, router=router, correction=bias, shared_up=shared[0],
                          shared_down=shared[1], shared_gate=gate)


def embeddings(cfg):
    x = noise(2001, 256, cfg.width)
    if not cfg.experts:
        return x
    # V3: four strong pairs beat a singleton with the highest individual score.
    # Expert 2 can displace a selected expert only through the correction bias.
    logits = torch.full((cfg.experts,), -2.0, device="cuda", dtype=BF)
    if cfg.groups > 1 and cfg.correction:
        for i in range(4):
            logits[32 * i] = 2.5 - i / 8
            logits[32 * i + 1] = 2.0 - i / 8
        logits[128] = 5
    else:
        logits[3:3 + cfg.topk] = 3 - torch.arange(cfg.topk, device="cuda") / 4
        if cfg.groups > 1:
            # Group 1 beats group 2 by maximum, and loses by top-two sum.
            logits[32], logits[64] = 2.625, 2.375
            logits[65] = 2.25
    logits[2] = 0
    offset = torch.arange(len(x), device="cuda")[:, None]
    if cfg.groups > 1:
        offset = offset * (cfg.experts // cfg.groups)
    columns = (torch.arange(cfg.experts, device="cuda") - offset) % cfg.experts
    x[:, :cfg.experts] = logits[columns]
    if cfg.groups > 1 and cfg.correction:
        # Four strong pairs moved to groups 1..4. Bias lifts group 0 above
        # group 4 only if applied before pruning whole groups.
        x[1, 0], x[1, 2] = 1.5625, 0.1
    return x


def route_oracle(layer, x):
    cfg = layer.cfg
    width = cfg.experts // cfg.groups
    bias = layer.bias.tolist() if cfg.correction else [0.0] * cfg.experts
    ids, weights = [], []
    for row in (x.double() @ layer.router.double().T).tolist():
        if cfg.score == "sigmoid":
            prob = [1 / (1 + math.exp(-v)) for v in row]
        else:
            peak = max(row)
            values = [math.exp(v - peak) for v in row]
            total = sum(values)
            prob = [v / total for v in values]
        order = [a + b for a, b in zip(prob, bias, strict=True)]
        groups = [range(i, i + width) for i in range(0, cfg.experts, width)]

        def score(group):
            best = sorted((order[i] for i in group), reverse=True)
            return sum(best[:2 if cfg.correction else 1])

        kept = sorted(groups, key=score, reverse=True)[:cfg.keep]
        candidates = [i for group in kept for i in group]
        picked = sorted(candidates, key=order.__getitem__, reverse=True)[:cfg.topk]
        selected = [prob[i] for i in picked]
        norm = sum(selected) if cfg.renorm else 1.0
        ids.append(picked)
        weights.append([cfg.scale * v / norm for v in selected])
    return torch.tensor(ids, device="cuda"), torch.tensor(weights, device="cuda", dtype=torch.float32)


def verify(layer, x, actual, route):
    cfg = layer.cfg

    def full(rows, inner, index):
        up, down = matrices(cfg, inner, index)
        h = rows.float() @ up.float().T
        if cfg.activation == "swiglu":
            h = h[:, :inner] * h[:, :inner].sigmoid() * h[:, inner:]
        else:
            h = h.clamp_min(0).square()
        return h @ down.float().T

    errors = {}
    if not cfg.experts:
        require(route is None, "dense layer routed")
        target = full(x, cfg.inner, 0)
    else:
        ids, weights = route_oracle(layer, x)
        selected, observed = route
        require(torch.equal(selected.long(), ids), "ordered routing mismatch")
        torch.testing.assert_close(observed, weights, atol=1e-7, rtol=1e-5)
        errors.update(weight_abs=(observed - weights).abs().max().item(),
                      selected=ids.unique().numel(), first_row=ids[0].tolist())
        if len(ids) > 1:
            errors["second_row"] = ids[1].tolist()
        target = torch.zeros_like(x, dtype=torch.float32)
        for index in ids.unique().tolist():
            rows, cols = torch.where(ids == index)
            y = full(x[rows], cfg.inner, index)
            target[rows] += weights[rows, cols, None] * y
        if cfg.shared:
            common = full(x, cfg.shared, cfg.experts)
            if cfg.shared_gate:
                common *= (x.float() @ layer.gate.float().T).sigmoid()
            target += common
    diff = actual.float() - target
    rel = (diff.norm(dim=-1) / target.norm(dim=-1)).max().item()
    require(rel <= 0.04, f"FFN per-token relative L2 {rel}")
    return dict(errors, max_rel_l2=rel, max_abs=diff.abs().max().item())


def exercise(team, name, cfg, plans):
    layer, table = build(cfg, team.rank), embeddings(cfg)
    prefix = list(range(128))
    prompts = {i: prefix + list(range(128 + i * 20, 147 + i * 20)) for i in (1, 2, 3)}
    label = json.dumps([name, SEED, asdict(cfg)], sort_keys=True)
    last = {}
    # Cancellation after the first sum is enqueued, then cold prefill and two forks.
    for ids, start, length, abort in [([1], 0, 128, True), ([1], 0, 128, False),
                                      ([1], 128, 19, False), ([1], 147, 1, False),
                                      ([2, 3], 128, 19, False), ([2, 3], 147, 1, False)]:
        if team.driver and (not start or (len(ids) == 2 and start == 128)):
            for rid in ids:
                require(team.driver.submit(rid, prompts[rid], 2), "admission failed")
        shape = (len(ids) * length, cfg.width)
        record = {"case": name, "shape": shape, "start": start}
        predictions = {}
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])

        def compute(rows, team):
            require([r.rid for r in rows] == ids, "batch mismatch")
            for row in rows:
                expected = prompts[row.rid][start:start + length] if start < 147 else [last[row.rid]]
                require(row.start == start and row.tokens == expected, "wrong input")
            x = table[[v for row in rows for v in row.tokens]]
            torch.cuda.synchronize()
            with prof:
                y, route = layer.partial(x)
                team.reduce(label, y)
            record["metrics"] = verify(layer, x, y, route)
            torch.cuda.synchronize()
            # A deterministic fixture token exercises the scheduler, with no language head.
            tokens = y.view(len(rows), length, -1)[:, -1, :256].argmax(-1).tolist()
            predictions.update(zip(ids, tokens, strict=True))
            return tokens

        script = [Collective("sum", label, shape, str(BF))]
        decision, events = team.run(lambda rows: script, compute, lambda i: abort and i == 0)
        require(decision == ("abort" if abort else "commit"), "unexpected TP decision")
        require(team.completed == [("sum", label, shape[0] * cfg.width * 2)], "bad payload")
        kernels = launches(prof)
        for kernel in kernels:
            for key in ("grid", "block"):
                dims = kernel[key]
                require(dims and len(dims) == 3 and min(dims) > 0, f"missing {key} in {kernel}")
        names = [k["name"].lower() for k in kernels]
        require(sum("fused_moe_kernel" in s for s in names) == (2 if cfg.experts else 0),
                f"wrong fused expert launch count {names}")
        nccl = [s for s in names if "nccl" in s]
        require(len(nccl) == 1 and "allreduce" in nccl[0], "unexpected NCCL trace")
        record.update(plan=asdict(team.plan), events=[asdict(e) for e in events], decision=decision,
                      launches=kernels, payload=team.completed[0][2], rows=[asdict(r) for r in team.rows])
        plans.append(record)
        require([e.rid for e in events] == ids, "wrong publication recipients")
        if abort:
            require(all(e.reason == "cancelled" and e.token is None for e in events), "leaked token")
            if team.driver:
                stats = team.driver.stats()
                require(not any(stats[k] for k in ("active", "pinned", "committed", "cached")),
                        "cancelled pages leaked")
            continue
        if start == 0 and cfg.experts:
            first = record["metrics"]["first_row"]
            if cfg.correction:
                require(2 in first, "bias did not affect the selected experts")
            if name == "v3_moe_bf16":
                require(128 not in first, "singleton group escaped the top-two filter")
                second = record["metrics"]["second_row"]
                require(2 in second and all(i < 128 for i in second), "biased group probe failed")
            if name == "policy_probe":
                require(32 in first and 64 not in first, "group maximum probe failed")
        for e in events:
            expected = predictions[e.rid] if start >= 128 else None
            require(e.token == expected and e.finished == (start == 147),
                    "incorrect scheduler publication")
            last[e.rid] = e.token


@torch.no_grad()
def main(binary, controller, *selected):
    rank = int(os.environ["LOCAL_RANK"])
    require(torch.cuda.device_count() == 2, "need two local CUDA devices")
    torch.cuda.set_device(rank)
    require(torch.cuda.is_bf16_supported(including_emulation=False), "native BF16 required")
    require(version("sglang") == "0.5.6.post2", "expected SGLang 0.5.6.post2")
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", tp_size=2))
    torch.backends.cuda.matmul.allow_tf32 = False
    available = cases()
    chosen = {name: available[name] for name in selected or available}
    timeout = timedelta(minutes=5)
    dist.init_process_group("nccl", timeout=timeout)
    control = dist.new_group(backend="gloo", timeout=timeout)
    report = dict(rank=rank, seed=SEED, synthetic=True, passed=False, plans=[], scheduler={},
                  cases={k: asdict(v) for k, v in chosen.items()}, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(),
                  sglang=version("sglang"))
    try:
        dist.barrier(device_ids=[rank])
        torch.cuda.synchronize()
        with ExitStack() as stack:
            driver = gate = None
            if rank == 0:
                driver = Driver(binary, 64, 16, 2, 128)
                stack.callback(driver.close)
                gate = stack.enter_context(Leader(controller, epoch=1))
            team = Team(control, driver, gate, epoch=1)
            for name, cfg in chosen.items():
                before = driver.stats()["hits"] if driver else 0
                exercise(team, name, cfg, report["plans"])
                if driver:
                    stats = report["scheduler"][name] = driver.stats()
                    require(stats["hits"] - before == 256, "missing fork hits")
                    require(not any(stats[k] for k in ("pinned", "active", "waiting", "committed")),
                            "unretired pages")
                    require(driver.flush(), "flush failed")
        torch.cuda.synchronize()
        dist.barrier(group=control)
        report["passed"] = True
    finally:
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        output = Path("results")
        output.mkdir(exist_ok=True)
        (output / f"moe-{rank}.json").write_text(json.dumps(report, indent=2))
        dist.destroy_process_group(control)
        dist.destroy_process_group()


if __name__ == "__main__":
    main(*sys.argv[1:])
