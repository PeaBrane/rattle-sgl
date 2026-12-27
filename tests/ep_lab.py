"""Two GPU EP2 correctness fixture. See tests.ep_check for offline receipt checks."""

import hashlib
import json
import os
import sys
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist
from torch.profiler import ProfilerActivity, profile

from protocols.ranks.adapter import Plan
from serving.driver import Driver
from serving.ep import Exchange, ExpertLeader, ExpertShard, assignments, ports
from serving.ranks import Team
from tests.ep_check import CASES, check
from tests.moe_lab import BF, SEED, cases, matrices, noise, route_oracle
from tests.ranks import launches, require


def fixture(rank):
    cfg = cases()["nemotron"]
    size = cfg.experts // 2
    up = torch.empty(size, cfg.inner, cfg.width, device="cuda", dtype=BF)
    down = torch.empty(size, cfg.width, cfg.inner, device="cuda", dtype=BF)
    for local in range(size):
        a, b = matrices(cfg, cfg.inner, rank * size + local)
        up[local].copy_(a)
        down[local].copy_(b)
    shared = matrices(cfg, cfg.shared, cfg.experts)
    router = torch.eye(cfg.experts, cfg.width, device="cuda", dtype=BF)
    bias = torch.zeros(cfg.experts, device="cuda", dtype=torch.float32)
    bias[2] = 0.48
    layer = ExpertShard(cfg, up, down, shared, router, bias)

    # Six candidates plus a lower raw score for expert 2. Correction must
    # replace the last one. Tokens 0 and 1 exercise a nontrivial inverse.
    choices = [[64, 65, 66, 67, 68, 3], [80, 3, 81, 82, 83, 84], [3, 4, 5, 6, 7, 8]]
    for token in range(3, 256):
        candidates = [(token * 11 + 29 * i) % cfg.experts for i in range(7)]
        choices.append([v for v in candidates if v != 2][:6])
    table = noise(2001, 256, cfg.width)
    table[:, :cfg.experts] = -2
    table[:, 2] = 0
    scores = 3 - torch.arange(6, device="cuda", dtype=BF) / 4
    table[torch.arange(256, device="cuda")[:, None], torch.tensor(choices, device="cuda")] = scores
    return layer, table


def placement_matches(views, jobs):
    for source in (0, 1):
        for owner in (0, 1):
            expected = [j for j in jobs if j.source == source and j.owner == owner]
            sent = [j for j in views[source][0] if j.owner == owner]
            received = [j for j in views[owner][1] if j.source == source]
            if sent != expected or received != expected:
                return False
    return True


def prepare(team, rows, layer, table, name):
    x = table[[token for row in rows for token in row.tokens]]
    ids, weights = layer.route(x)
    expected, scales = route_oracle(layer, x)
    require(torch.equal(ids, expected), "routing differs from FP64 oracle")
    require((ids[:, 0] == 2).all().item(), "missing bias-driven replacement")
    torch.testing.assert_close(weights, scales, atol=1e-7, rtol=1e-5)
    sources = [rank for rank, row in enumerate(rows) for _ in row.tokens]
    jobs, matrix = assignments(sources, ids.tolist(), layer.cfg.experts)
    if name == "idle":
        require(matrix == (6, 0, 0, 0), "empty-rank case lost")
    elif name == "asymmetric" or name.startswith("cancel"):
        require(matrix == (1, 5, 2, 4), "asymmetric case lost")
    exchange = Exchange(team.rank, jobs, matrix, x, sources, weights, layer.cfg)
    views = [None, None]
    dist.all_gather_object(views, (exchange.outbound, exchange.inbound), group=team.group)
    require(placement_matches(views, jobs), "EP assignment order diverged")
    if name == "asymmetric":
        # Two arrivals from the same source have different expert IDs. Split
        # counts and activation rows alone cannot distinguish a swapped pair.
        altered = list(views[1][1])
        altered[0], altered[1] = altered[1], altered[0]
        require(not placement_matches([views[0], (views[1][0], altered)], jobs),
                "accepted reordered route metadata")
    descriptor = dict(seed=SEED, cfg=asdict(layer.cfg), name=name, rows=[asdict(r) for r in rows],
                      ids=ids.tolist(), weights=weights.tolist(), sources=sources, matrix=matrix,
                      dtype=str(x.dtype), operations=["dispatch", "combine"])
    text = json.dumps(descriptor, separators=(",", ":"), sort_keys=True)
    tag = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big") or 1
    team.seq += 1
    team.plan = Plan(team.epoch, team.seq, tag, 2)
    torch.cuda.synchronize()
    team._agree("ep plan", team.plan, text)

    def install():
        gate = team.gate
        gate.history.clear()
        pins = team.driver.stats()["pinned"]
        require(pins > 0, "scheduler pages not held")
        gate.command(team.plan, 0, counts=matrix)
        for rank in (0, 1):
            gate.command(team.plan, 1, rank, counts=matrix)
        return pins

    pins = team.leader(install)
    record = dict(plan=asdict(team.plan), pins=pins, stages=[], descriptor=descriptor,
                  weight_error=(weights - scales).abs().max().item())
    return exchange, expected, scales, record


def reference(layer, exchange, ids, weights, values, slots):
    if not exchange.local_ids:
        require(not values.numel() and not slots.numel(), "nonempty source result")
        return None
    cfg = layer.cfg
    source = exchange.source_x.float()
    selected = ids[exchange.local_ids]
    scale = weights[exchange.local_ids]

    def full(x, width, expert):
        up, down = matrices(cfg, width, expert)
        hidden = x @ up.float().T
        return hidden.clamp_min(0).square() @ down.float().T

    # Independently reconstruct each selected expert without its owner or pack order.
    target = torch.empty_like(slots, dtype=torch.float32)
    for index in selected.unique().tolist():
        row, slot = torch.where(selected == index)
        target[row, slot] = full(source[row], cfg.inner, index)
    combined = (target * scale[:, :, None]).sum(1) + full(source, cfg.shared, cfg.experts)

    def error(actual, expected):
        diff = actual.float() - expected
        rel = (diff.norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-8)).max().item()
        require(rel <= 0.04, f"unsharded FP32 mismatch {rel}")
        return dict(max_rel_l2=rel, max_abs=diff.abs().max().item())

    return dict(assignment=error(slots, target), output=error(values, combined))


def cancel(team, rows, pins):
    team.gate.command(team.plan, 4)
    for row in rows:
        require(team.driver.cancel(row.rid), "scheduler refused cancellation")
    require(team.driver.stats()["pinned"] == pins, "cancel released a page")


def stage(team, rows, layer, exchange, record, index, tensor, output, stop):
    p = team.plan
    pins = record["pins"]
    all_ports = [ports(exchange.matrix, r, index) for r in (0, 1)]
    split = all_ports[team.rank]
    valid = exchange.valid(tensor, output, index)
    team._agree("operands", p, index, all_ports, valid)
    require(valid, "unexpected all-to-all buffer")

    def grant():
        for rank, spec in enumerate(all_ports):
            wrong = (spec[0] + 1, *spec[1:])
            team.gate.command(p, 2, rank, index, wrong, reject=True)
            team.gate.command(p, 2, rank, index, spec)

    team.leader(grant)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        work = exchange.enqueue(tensor, output, index)
        team._agree("enqueued", p, index)
        if stop == index:
            team.leader(lambda: cancel(team, rows, pins))
        work.wait()
        if index == 0:
            require(torch.equal(output, exchange.expected), "received wrong activation order")
            result = layer.run(exchange)
        else:
            result = layer.combine(exchange)
        torch.cuda.synchronize()

    kernels = launches(prof)
    names = [k["name"].lower() for k in kernels]
    peer = 1 - team.rank
    require(not (split[peer] or split[2 + peer]) or any("nccl" in n for n in names),
            "missing NCCL for nonzero peer traffic")
    fused = sum("fused_moe_kernel" in n for n in names)
    require(fused == (2 if index == 0 and exchange.inbound else 0), "unexpected fused launches")
    record["stages"].append(dict(ordinal=index, split=split,
                                 send_bytes=tensor.numel() * tensor.element_size(),
                                 recv_bytes=output.numel() * output.element_size(),
                                 launches=kernels, enqueued=True, synchronized=True))
    return result


def acknowledge(team, rows, exchange, record, index, stop):
    p, pins = team.plan, record["pins"]
    torch.cuda.synchronize()
    team._agree("quiescent", p, index)

    def drain():
        gate = team.gate
        for rank in (0, 1):
            spec = ports(exchange.matrix, rank, index)
            gate.command(p, 3, rank, index, spec, reject=True)
            gate.command(replace(p, seq=p.seq - 1), 3, rank, index, spec, quiet=True, reject=True)
            gate.command(p, 5, reject=True)
            require(team.driver.stats()["pinned"] == pins, "early retirement")
            state = gate.command(p, 3, rank, index, spec, quiet=True)
        require(state[4:7] == (index + 1, 1, 1), "joint completion failed")
        if stop == "between" and index == 0:
            cancel(team, rows, pins)
        if index == 0 and stop in (0, "between"):
            gate.command(p, 2, 0, 1, ports(exchange.matrix, 0, 1), reject=True)

    team.leader(drain)


def finalize(team, rows, record, tokens, abort):
    p = team.plan
    team._agree("final", p, abort, tokens)

    def finish():
        require(team.driver.stats()["pinned"] == record["pins"], "lost pins before decision")
        state = team.gate.command(p, 5)
        team.gate.command(p, 5, reject=True)
        return state[8]

    decision = team.leader(finish)
    require(decision == (2 if abort else 1), "incorrect EP decision")
    team._agree("decision", p, decision)
    events = team.leader(lambda: team.driver.complete(rows, tokens))
    for row, event in zip(rows, events, strict=True):
        require(row.rid == event.rid and event.reason != "stale", "wrong scheduler event")
        if abort:
            require(event.reason == "cancelled" and event.token is None, "published after cancellation")
    team._agree("applied", p, events)

    def release():
        for rank in (0, 1):
            team.gate.command(p, 6, rank)
        return list(team.gate.history), team.driver.stats()

    history, scheduler = team.leader(release)
    record.update(decision="abort" if abort else "commit", history=history,
                  events=[asdict(e) for e in events], scheduler=scheduler)
    team.active = False
    return events


def exercise(team, report):
    layer, table = fixture(team.rank)
    prefix = list(range(3, 131))
    prompts = {r: prefix + list(range(132 + 19 * r, 151 + 19 * r)) for r in (1, 2, 3)}
    last = {}
    for name, rids, start, length, stop in CASES:
        require(not team.active, "prior plan not drained")
        team.active = True
        small = start == 0 and length == 1
        if team.driver and (not start or name == "fork"):
            for rid in rids:
                prompt = ([2] if name == "idle" else [rid - 1]) if small else prompts[rid]
                require(team.driver.submit(rid, prompt, 1 if small else 2), "admission failed")
        rows = team.leader(team.driver.plan if team.driver else None)
        require([r.rid for r in rows] == list(rids), "scheduler batch mismatch")
        for row in rows:
            if small:
                expected = [2] if name == "idle" else [row.rid - 1]
            elif start == 147:
                expected = [last[row.rid]]
            else:
                expected = prompts[row.rid][start:start + length]
            require(row.start == start and row.tokens == expected, "wrong scheduler input")

        exchange, ids, weights, record = prepare(team, rows, layer, table, name)
        report["plans"].append(record)
        expert = stage(team, rows, layer, exchange, record, 0, exchange.send, exchange.recv, stop)
        acknowledge(team, rows, exchange, record, 0, stop)
        tokens = [0] * len(rows)
        if stop not in (0, "between"):
            result, slots = stage(team, rows, layer, exchange, record, 1, expert, exchange.back, stop)
            record["reference"] = reference(layer, exchange, ids, weights, result, slots)
            if stop is None:
                local = int(result[-1, :256].argmax().item()) if exchange.local_ids else None
                parts = [None, None]
                dist.all_gather_object(parts, local, group=team.group)
                tokens = parts[:len(rows)]
                require(all(type(t) is int for t in tokens), "missing fixture token")
            acknowledge(team, rows, exchange, record, 1, stop)
        events = finalize(team, rows, record, tokens, stop is not None)
        for event in events:
            if event.token is not None:
                last[event.rid] = event.token
        if team.driver:
            print(name, record["decision"], exchange.matrix, record["scheduler"], flush=True)


@torch.no_grad()
def main(binary, controller):
    rank = int(os.environ["LOCAL_RANK"])
    require(torch.cuda.device_count() == 2, "requires two CUDA devices")
    torch.cuda.set_device(rank)
    require(torch.cuda.is_bf16_supported(including_emulation=False), "requires native BF16")
    require(version("sglang") == "0.5.6.post2", "expected SGLang 0.5.6.post2")
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", tp_size=2))
    torch.backends.cuda.matmul.allow_tf32 = False
    timeout = timedelta(minutes=3)
    dist.init_process_group("nccl", timeout=timeout)
    control = dist.new_group(backend="gloo", timeout=timeout)
    report = dict(rank=rank, seed=SEED, synthetic=True, passed=False, plans=[],
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  nccl=torch.cuda.nccl.version(), sglang=version("sglang"))
    output = Path("results")
    output.mkdir(exist_ok=True)
    try:
        dist.barrier(device_ids=[rank])
        torch.cuda.synchronize()
        with ExitStack() as stack:
            driver = gate = None
            if rank == 0:
                driver = Driver(binary, 64, 16, 2, 128)
                stack.callback(driver.close)
                gate = ExpertLeader(controller, 19)
                stack.callback(gate.close)
            team = Team(control, driver, gate, epoch=19)
            exercise(team, report)
        torch.cuda.synchronize()
        dist.barrier(group=control)
        report["passed"] = True
    finally:
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        (output / f"ep-{rank}.json").write_text(json.dumps(report, allow_nan=False, indent=2))
        if report["passed"]:
            dist.barrier(group=control)
        dist.destroy_process_group(control)
        dist.destroy_process_group()
    if rank == 0:
        check(output)


if __name__ == "__main__":
    main(*sys.argv[1:])
