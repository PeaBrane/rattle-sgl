"""Two GPU integration test and torch-free checker of its per-rank receipts."""

import json
import os
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

from protocols.ranks.adapter import Leader, Plan
from serving.driver import Driver

# cancellation point, request ids, start, input length
CASES = [
    (None, [1], 0, 128), (1, [1], 0, 128),
    (-1, [1], 0, 128), (-1, [1], 128, 19), (-1, [1], 147, 1),
    (-1, [2, 3], 128, 19), (-1, [2, 3], 147, 1),
]
LAYERS = "M*EME"


def require(ok, reason):
    if not ok:
        raise AssertionError(reason)


def next_plan(p):
    return Plan(p.epoch, p.seq + 1, p.tag, p.count)


class Faults:
    """Inject delayed and impossible commands at the real leader's controller pipe."""

    def __init__(self, gate, driver):
        self.gate, self.driver = gate, driver
        self.rejected = Counter()
        self.previous = None

    def reject(self, label, result):
        require(not result, f"controller accepted {label}")
        self.rejected[label] += 1

    def propose(self, p):
        self.reject("nonleader", self.gate.propose(p, rank=1))
        self.reject("future", self.gate.propose(next_plan(p)))
        require(self.gate.propose(p), "proposal failed")
        self.reject("duplicate_plan", self.gate.propose(p))
        self.reject("unready", self.gate.launch(p, 0, 0))
        if self.previous:
            self.reject("stale_plan", self.gate.ready(self.previous, 1))
        self.previous = p
        self.pinned = self.driver.stats()["pinned"]
        require(self.pinned > 0, "no pins at proposal")
        return True

    def ready(self, p, rank):
        return self.gate.ready(p, rank)

    def launch(self, p, rank, index):
        require(self.gate.launch(p, rank, index), "valid launch refused")
        self.reject("duplicate_launch", self.gate.launch(p, rank, index))
        self.reject("reordered", self.gate.launch(p, rank, index + 1))
        return True

    def done(self, p, rank, index):
        stale = Plan(p.epoch - 1, p.seq, p.tag, p.count)
        other = Plan(p.epoch, p.seq, 1 if p.tag != 1 else 2, p.count)
        self.reject("old_epoch", self.gate.done(stale, rank, index))
        self.reject("wrong_tag", self.gate.done(other, rank, index))
        self.reject("early_finish", self.gate.finish(p))
        require(self.gate.done(p, rank, index), "valid completion refused")
        self.reject("duplicate_done", self.gate.done(p, rank, index))
        return True

    def cancel(self, p):
        require(self.gate.cancel(p), "cancellation refused")
        self.reject("duplicate_cancel", self.gate.cancel(p))
        return True

    def finish(self, p):
        require(self.driver.stats()["pinned"] == self.pinned, "premature page release")
        decision = self.gate.finish(p)
        self.reject("duplicate_finish", self.gate.finish(p))
        require(self.gate.decision(p) == decision, "decision replay")
        return decision

    def release(self, p, rank):
        self.reject("premature_next", self.gate.propose(next_plan(p)))
        require(self.gate.release(p, rank), "release refused")
        self.reject("duplicate_release", self.gate.release(p, rank))
        return True


def schedule(rows):
    from serving.ranks import Collective

    n, t = len(rows), len(rows[0].tokens)
    for i, kind in enumerate(LAYERS):
        yield Collective("sum", f"{i}.{kind}", (n * t, 2688), "torch.bfloat16")
    yield Collective("gather", "head", (n, 65536), "torch.bfloat16")


def forward(engine, batch, team):
    import torch
    import torch.nn.functional as F

    k = engine.k
    x = engine.embed[batch.ids[:, batch.start:].flatten()]
    values = {}
    for index, layer in enumerate(engine.layers):
        y, data = layer.run(k.norm(x), batch)
        team.reduce(f"{index}.{LAYERS[index]}", y)
        data["residual_update"] = y
        values.update({f"{index}.{name}": value for name, value in data.items()})
        x = x + y
    tail = k.norm(x.view(batch.n, batch.t, -1)[:, -1])
    local = F.linear(tail, k.shard(engine.head, engine.rank))
    gathered = torch.empty(2 * batch.n, k.VOCAB // 2, device="cuda", dtype=k.DTYPE)
    team.gather("head", gathered, local)
    values["logits"] = torch.cat(gathered.chunk(2), -1)
    return values


def launches(prof):
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(file))
        events = json.loads(file.read_text())["traceEvents"]
    kernels = []
    for event in sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"]):
        name = event["name"].lower()
        if not any(key in name for key in ("nccl", "selective_scan_update", "chunk_scan_fwd",
                                           "causal_conv1d", "fused_moe_kernel",
                                           "prefillwithpagedkvcache")):
            continue
        args = event.get("args", {})
        kernels.append(dict(name=event["name"], grid=args.get("grid"), block=args.get("block")))
    return kernels


def check_trace(record, case):
    point, rids, start, length = case
    n = len(rids)
    count = 0 if point is None else 2 if point == 1 else 6
    expected = [["sum", f"{i}.{k}", n * length * 2688 * 2] for i, k in enumerate(LAYERS)]
    expected.append(["gather", "head", n * 65536 * 2])
    require(record["collectives"] == expected[:count], "collective order or size")
    names = [e["name"].lower() for e in record["launches"]]
    nccl = [name for name in names if "nccl" in name]
    ops = (["allreduce"] * 5 + ["allgather"])[:count]
    require(len(nccl) == count and all(op in name for op, name in zip(ops, nccl)),
            f"unexpected NCCL kernels {nccl}")
    if not count:
        require(not names, "launch during early cancellation")
        return
    scan = "selective_scan_update" if length == 1 else "chunk_scan_fwd"
    mamba = 2 if count == 6 else 1
    for key, minimum in [(scan, mamba), ("causal_conv1d", mamba), ("prefillwithpagedkvcache", 1),
                         ("fused_moe_kernel", 4 if count == 6 else 0)]:
        require(sum(key in name for name in names) >= minimum, f"missing {key}")


def check(directory):
    reports = [json.loads((directory / f"ranks-{i}.json").read_text()) for i in range(2)]
    for i, report in enumerate(reports):
        require(report["passed"] and report["rank"] == i and report["fenced"], "incomplete rank")
        require(report["missing_gather"] == ["asymmetric", "both"], "missing gather checks")
        require(report["seed"] == 20261226 and report["slice"] == LAYERS, "wrong fixture")
        require(len(report["plans"]) == len(CASES), "missing plan")
    ticket = 0
    for seq, case in enumerate(CASES, 1):
        point, ids, start, t = case
        a, b = [r["plans"][seq - 1] for r in reports]
        for key in ("plan", "rows", "decision", "events", "collectives"):
            require(a[key] == b[key], f"rank disagreement on {key}")
        require(a["plan"][:2] == [2, seq] and a["plan"][2] and a["plan"][3] == 6, "bad plan")
        require(a["decision"] == ("commit" if point == -1 else "abort"), "wrong decision")
        for rid, row, event in zip(ids, a["rows"], a["events"], strict=True):
            ticket += 1
            require((row["rid"], row["ticket"], row["start"], len(row["tokens"])) ==
                    (rid, ticket, start, t), "wrong scheduler plan")
            require(event["rid"] == rid and event["finished"] == (point != -1 or start == 147),
                    "wrong retirement")
            if point != -1:
                require(event["token"] is None and event["reason"] == "cancelled", "abort emitted")
        for record in (a, b):
            check_trace(record, case)
            if point == -1:
                metrics = record["errors"]
                fields = {"M": ("conv", "state", "scan"), "*": ("kv", "context"),
                          "E": ("routing",)}
                keys = {f"{i}.{key}" for i, kind in enumerate(LAYERS)
                        for key in (*fields[kind], "residual_update")}
                require(set(metrics) == keys | {"logits"}, "incomplete state comparison")
                for key in keys:
                    if key.endswith(".routing"):
                        require(metrics[key]["unique_experts"] >= 6, "missing routes")
                    else:
                        require(metrics[key]["max_rel_l2"] <= 0.05, f"reference mismatch {key}")
                require(metrics["logits"] == a["errors"]["logits"], "divergent logits")
                require(metrics["logits"]["max_rel_l2"] <= 0.025 and metrics["logits"]["gap"] <= 0.1,
                        "reference mismatch")
                for event, token in zip(record["events"], metrics["logits"]["tokens"], strict=True):
                    require(event["token"] == (token if start else None), "bad output token")
    leader = reports[0]
    for key in ("nonleader", "future", "duplicate_plan", "unready", "stale_plan", "old_epoch",
                "wrong_tag", "duplicate_launch", "duplicate_done", "reordered", "early_finish",
                "duplicate_cancel", "duplicate_finish", "premature_next", "duplicate_release"):
        require(leader["rejected"].get(key, 0) > 0, f"missing fault {key}")
    stats = leader["scheduler"]
    require(stats["hits"] == 256 and all(stats[key] == 0 for key in
            ("active", "waiting", "pinned", "committed")), "not drained")
    fenced = leader["fenced_scheduler"]
    require(fenced["active"] == fenced["pinned"] == 1, "divergence released a page")
    print("Verified both TP2 histories, five commits, two aborts and divergence fencing.")


def exercise(team, engine, report):
    import torch
    from torch.profiler import ProfilerActivity, profile

    from serving.ranks import Divergence
    from tests.hybrid_lab import Batch

    driver, k = team.driver, engine.k
    prefix = list(range(1000, 1128))
    prompts = {i: prefix + list(range(i * 200, i * 200 + 19)) for i in (1, 2, 3)}
    histories = {1: [], 2: prefix.copy(), 3: prefix.copy()}
    last = {}
    for seq, case in enumerate(CASES, 1):
        point, ids, start, t = case
        aborted = point != -1
        record = {}
        if driver and seq in (1, 2, 3, 6):
            for rid in ids:
                prompt = list(range(500, 628)) if aborted else prompts[rid]
                require(driver.submit(rid, prompt, 2), "submission failed")

        def compute(rows, team):
            for row in rows:
                expected = (list(range(500, 628)) if aborted else
                            prompts[row.rid][start:start + t] if start < 147 else [last[row.rid]])
                require(row.tokens == expected and row.start == start, "wrong model input")
            batch = Batch(rows, {1: []} if aborted else histories, k.PAGE, k.PAGES)
            values = forward(engine, batch, team)
            metrics = engine.check(values, batch)
            record["errors"] = metrics
            return metrics["logits"]["tokens"]

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            decision, events = team.run(schedule, compute, lambda issued: issued == point)
        p = team.plan
        record.update(plan=[p.epoch, p.seq, p.tag, p.count], rows=[asdict(r) for r in team.rows],
                      decision=decision, events=[asdict(e) for e in events],
                      collectives=[list(c) for c in team.completed], launches=launches(prof))
        report["plans"].append(record)
        check_trace(record, case)
        require([r.rid for r in team.rows] == ids, "unexpected scheduler order")
        require(decision == ("abort" if aborted else "commit"), "wrong decision")
        if aborted:
            require(all(e.token is None and e.reason == "cancelled" for e in events),
                    "cancelled plan emitted output")
            # Both cancellations start cold. Drop any staged recurrent checkpoints.
            for layer in engine.layers:
                if isinstance(layer, k.Mamba):
                    layer.saved.clear()
            if driver:
                stats = driver.stats()
                require(not any(stats[key] for key in ("cached", "pinned", "active", "committed")),
                        "aborted pages published or leaked")
        else:
            for event in events:
                if event.token is not None:
                    last[event.rid] = event.token
        if driver:
            print(json.dumps({"plan": record["plan"], "decision": decision,
                              "events": record["events"], "collectives": team.completed}), flush=True)

    if driver:
        report["scheduler"] = driver.stats()
        require(driver.submit(1, list(range(1530, 1546)), 1), "fencing request")

    def mismatch(rows, team):
        width = k.WIDTH - team.rank
        team.reduce("0.M", torch.zeros(len(rows[0].tokens), width, device="cuda", dtype=k.DTYPE))
        raise AssertionError("mismatched shape reached NCCL")

    try:
        team.run(schedule, mismatch)
    except Divergence as exc:
        require(str(exc) == "rank disagreement at operand", "unexpected divergence")
    else:
        raise AssertionError("rank divergence accepted")
    require(not team.completed, "collective on mismatched operands")
    try:
        team.run(schedule, mismatch)
    except Divergence as exc:
        require(str(exc) == "previous plan still outstanding", "team resumed")
    else:
        raise AssertionError("failed team accepted another plan")
    if driver:
        stats = driver.stats()
        require(stats["active"] == stats["pinned"] == 1, "failed batch reclaimed")
        require(team.gate.gate.decision(team.plan) is None, "failed batch committed")
        report["fenced_scheduler"] = stats
        report["rejected"] = team.gate.rejected
    report["fenced"] = True


def reject_missing_output(binary, controller, control, rank):
    import torch
    from serving.ranks import Collective, Divergence, Team

    refused = []
    for epoch, case in enumerate(("asymmetric", "both"), 3):
        with ExitStack() as stack:
            driver = gate = None
            if rank == 0:
                driver = Driver(binary, 2, 16, 1, 16)
                stack.callback(driver.close)
                gate = stack.enter_context(Leader(controller, epoch=epoch))
                require(driver.submit(1, [17], 1), "missing output test submit")
            team = Team(control, driver, gate, epoch=epoch)
            operand = torch.zeros(8, device="cuda")
            output = torch.empty(16, device="cuda") if rank and case == "asymmetric" else None
            script = [Collective("gather", "head", (8,), str(operand.dtype))]

            def attempt(rows, team):
                team.gather("head", output, operand)
                raise AssertionError("missing output reached NCCL")

            try:
                team.run(lambda rows: script, attempt)
            except Divergence as exc:
                expected = "rank disagreement at operand" if case == "asymmetric" else "unexpected collective 0"
                require(str(exc) == expected and not team.completed, "wrong gather fence")
            else:
                raise AssertionError("missing output accepted")
            if driver:
                require(driver.stats()["pinned"] == 1 and gate.decision(team.plan) is None,
                        "missing gather output retired a plan")
            refused.append(case)
    return refused


def main(binary, controller):
    import torch
    import torch.distributed as dist

    from serving.ranks import Team
    from tests.hybrid_lab import SEED, SLICE, Slice

    rank = int(os.environ["LOCAL_RANK"])
    require(torch.cuda.is_available() and torch.cuda.device_count() == 2, "two GPUs required")
    torch.cuda.set_device(rank)
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
    from tests import hybrid_kernels as k

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", tp_size=2))
    require(SLICE == LAYERS, "unexpected model")
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    timeout = timedelta(minutes=5)
    dist.init_process_group("nccl", timeout=timeout)
    control = dist.new_group(backend="gloo", timeout=timeout)
    report = dict(rank=rank, gpu=torch.cuda.get_device_name(rank), seed=SEED, slice=SLICE,
                  torch=torch.__version__, cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(),
                  synthetic=True, plans=[], passed=False)
    try:
        report["missing_gather"] = reject_missing_output(binary, controller, control, rank)
        with torch.no_grad(), ExitStack() as stack:
            driver = gate = None
            if rank == 0:
                driver = Driver(binary, k.PAGES, k.PAGE, 2, k.CHUNK)
                stack.callback(driver.close)
                gate = Faults(stack.enter_context(Leader(controller, epoch=2)), driver)
            team = Team(control, driver, gate, epoch=2)
            dist.barrier(device_ids=[rank])
            torch.cuda.synchronize()
            exercise(team, Slice(k, rank), report)
        torch.cuda.synchronize()
        dist.barrier(group=control)
        report["passed"] = True
    finally:
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        output = Path("results")
        output.mkdir(exist_ok=True)
        (output / f"ranks-{rank}.json").write_text(json.dumps(report, indent=2))
        if report["passed"]:
            dist.barrier(group=control)
        dist.destroy_process_group(control)
        dist.destroy_process_group()
    if rank == 0:
        check(output)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check(Path(sys.argv[2]))
    else:
        main(*sys.argv[1:])
