"""Two CUDA ranks, one checked scheduler, no checkpoint or network downloads."""

import json
import os
import sys
import tempfile
from collections import Counter
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from serving.driver import Driver

SEED = 20261226
SLICE = "M*EME"


def require(ok, message):
    if not ok:
        raise AssertionError(message)


class Batch:
    def __init__(self, rows, histories, page, capacity):
        self.rows = rows
        self.n, self.start, self.t = len(rows), rows[0].start, len(rows[0].tokens)
        self.end = self.start + self.t
        self.before, self.after = [], []
        used, written = set(), set()
        ids = []
        for row in rows:
            history = histories[row.rid]
            require(row.start == self.start and len(row.tokens) == self.t, "unexpected ragged batch")
            require(len(history) == self.start, "prefix length mismatch")
            require(len(row.pages) == len(set(row.pages)) == (self.end + page - 1) // page,
                    "bad page table")
            require(min(row.pages) >= 0 and max(row.pages) < capacity, "page out of range")
            writes = row.pages[self.start // page:]
            require(used.isdisjoint(writes) and written.isdisjoint(row.pages), "writable page alias")
            used.update(row.pages)
            written.update(writes)
            prefix = tuple(row.pages[:(self.start + page - 1) // page])
            self.before.append((tuple(history), prefix))
            history.extend(row.tokens)
            self.after.append((tuple(history), tuple(row.pages)))
            ids.append(history)
        self.ids = torch.tensor(ids, device="cuda")


class Slice:
    def __init__(self, kernels, rank):
        self.k = kernels
        self.rank = rank
        self.embed = kernels.noise(kernels.VOCAB, kernels.WIDTH)
        # Give six different router columns a margin over the remaining 122.
        # Their identities change with token ID. This makes exact set checks
        # meaningful across BF16 reduction order changes.
        self.embed[:, :128] = 0
        cols = torch.arange(6, device="cuda") * 19
        rows = torch.arange(kernels.VOCAB, device="cuda")[:, None]
        self.embed.scatter_(1, (rows + cols) % 128, 5.0)
        kinds = {"M": kernels.Mamba, "*": kernels.Attention, "E": kernels.Experts}
        self.layers = [kinds[letter](rank) for letter in SLICE]
        self.head = kernels.noise(kernels.VOCAB, kernels.WIDTH, scale=kernels.WIDTH**-0.5)

    def forward(self, batch):
        k = self.k
        x = self.embed[batch.ids[:, batch.start:].flatten()]
        values, collectives = {}, []
        for index, layer in enumerate(self.layers):
            y, data = layer.run(k.norm(x), batch)
            require(y.shape == x.shape and y.dtype == k.DTYPE and y.is_cuda, "bad TP partial")
            dist.all_reduce(y)
            collectives.append(("sum", index, y.numel() * y.element_size()))
            data["residual_update"] = y
            values.update({f"{index}.{name}": val for name, val in data.items()})
            x = x + y
        tail = k.norm(x.view(batch.n, batch.t, -1)[:, -1])
        local = F.linear(tail, k.shard(self.head, self.rank))
        gathered = torch.empty(2 * batch.n, k.VOCAB // 2, device="cuda", dtype=k.DTYPE)
        dist.all_gather_into_tensor(gathered, local)
        collectives.append(("gather", "head", local.numel() * local.element_size()))
        values["logits"] = torch.cat(gathered.chunk(2), -1)
        torch.cuda.synchronize()
        return values, collectives

    def check(self, actual, batch):
        k = self.k
        x = self.embed[batch.ids.flatten()]
        expected = {}
        for index, layer in enumerate(self.layers):
            y, data = layer.reference(k.norm(x), batch)
            data["residual_update"] = y.view(batch.n, batch.end, -1)[:, -batch.t:].flatten(0, 1)
            expected.update({f"{index}.{name}": val for name, val in data.items()})
            x = x + y
        expected["logits"] = F.linear(k.norm(x.view(batch.n, batch.end, -1)[:, -1]), self.head)
        require(actual.keys() == expected.keys(), "missing reference comparison")
        metrics = {}
        for name, target in expected.items():
            observed = actual[name]
            require(observed.shape == target.shape and observed.is_cuda, f"{name} shape/device")
            if name.endswith(".routing"):
                require(torch.equal(observed, target), f"{name} expert mismatch")
                metrics[name] = {"unique_experts": observed.unique().numel()}
                continue
            diff = (observed.float() - target.float()).reshape(batch.n, -1)
            # Check each fork separately, including both key and value for that fork.
            if name.endswith(".kv"):
                diff = (observed.float() - target.float()).transpose(0, 1).reshape(batch.n, -1)
                target = target.transpose(0, 1)
            scale = target.float().reshape(batch.n, -1).norm(dim=-1)
            error = (diff.norm(dim=-1) / scale).max().item()
            metrics[name] = {"max_rel_l2": error, "max_abs": diff.abs().max().item()}
            threshold = 0.025 if name == "logits" else 0.05
            require(error <= threshold, f"{name} relative L2 {error} exceeds {threshold}")
        logits = expected["logits"].float()
        chosen = actual["logits"].argmax(-1, keepdim=True)
        gap = (logits.amax(-1, keepdim=True) - logits.gather(1, chosen)).max().item()
        require(gap <= 0.1, f"greedy reference gap {gap}")
        metrics["logits"].update(gap=gap, tokens=chosen.flatten().tolist(),
                                 reference=logits.argmax(-1).tolist())
        torch.cuda.synchronize()
        return metrics


def launches(prof, batch):
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(file))
        events = json.loads(file.read_text())["traceEvents"]
    calls = Counter()
    for e in events:
        if e.get("cat") != "kernel":
            continue
        args = e.get("args", {})
        calls[(e["name"], tuple(args.get("grid", [])), tuple(args.get("block", [])))] += 1
    required = {
        "recurrent": "selective_scan_update" if batch.t == 1 else "chunk_scan_fwd",
        "convolution": "causal_conv1d",
        "experts": "fused_moe_kernel",
        "paged_attention": "prefillwithpagedkvcache",
        "tp": "nccl",
    }
    matched = {}
    for family, key in required.items():
        found = [{"name": name, "grid": grid, "block": block, "calls": count}
                 for (name, grid, block), count in calls.items() if key in name.lower()]
        require(found, f"missing {family} GPU launch ({key}); CUDA kernels: {list(calls)[:30]}")
        matched[family] = found
    if batch.t == 1:
        for event in matched["recurrent"]:
            if event["grid"]:
                require(event["grid"] == (16, batch.n, 32), "selective update grid")
            if event["block"]:
                require(event["block"] == (128, 1, 1), "selective update block")
    return matched


def exercise(engine, driver, report):
    k = engine.k
    prefix = list(range(1000, 1000 + k.CHUNK))
    histories = {1: [], 2: prefix.copy(), 3: prefix.copy()}
    version = ticket = 0
    for rids, starts in [([1], [0, 128, 147, 148]), ([2, 3], [128, 147, 148])]:
        prompts = {i: prefix + list(range(i * 200, i * 200 + 19)) for i in rids}
        if driver:
            for rid, prompt in prompts.items():
                require(driver.submit(rid, prompt, 3), f"admission failed {rid}")
        last = {}
        for start in starts:
            version += 1
            message = [(version, driver.plan()) if driver else None]
            dist.broadcast_object_list(message, src=0, device=torch.device("cuda", engine.rank))
            serial, rows = message[0]
            require(serial == version and [r.rid for r in rows] == rids, "bad plan version or IDs")
            for row in rows:
                ticket += 1
                require(row.ticket == ticket and row.start == start, "stale ticket or wrong hit")
                expected = (prompts[row.rid][start:start + k.CHUNK]
                            if start < 147 else [last[row.rid]])
                require(row.tokens == expected, "unexpected scheduler input")
            batch = Batch(rows, histories, k.PAGE, k.PAGES)
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                values, collectives = engine.forward(batch)
            evidence = launches(prof, batch)
            metrics = engine.check(values, batch)
            tokens = metrics["logits"]["tokens"]
            last = dict(zip(rids, tokens, strict=True))
            report["plans"].append({
                "version": serial, "rids": rids, "tickets": [r.ticket for r in rows],
                "start": batch.start, "length": batch.t, "pages": [r.pages for r in rows],
                "launches": evidence, "collective_input_bytes": collectives, "errors": metrics,
            })
            # Complete only after both ranks have validated and synchronized.
            dist.barrier(device_ids=[engine.rank])
            if driver:
                events = driver.complete(rows, tokens)
                for event in events:
                    require(event.token == (None if batch.end < 147 else last[event.rid]),
                            "unexpected completion")
                    require(event.finished == (batch.end == 149), "unexpected retirement")
                print(json.dumps({"version": serial, "rids": rids, "start": start,
                                  "logits": metrics["logits"]}), flush=True)
    if driver:
        stats = driver.stats()
        require(stats["hits"] == 2 * k.CHUNK, "missing scheduler prefix hits")
        require(not (stats["active"] or stats["waiting"] or stats["pinned"]), "not drained")
        report["scheduler"] = stats


@torch.no_grad()
def main(binary):
    rank = int(os.environ["LOCAL_RANK"])
    require(torch.cuda.is_available() and torch.cuda.device_count() == 2, "requires two visible GPUs")
    torch.cuda.set_device(rank)
    # SGLang and FlashInfer inspect accelerator support at import time.
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
    from tests import hybrid_kernels as k

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", tp_size=2))
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    driver = None
    report = {
        "rank": rank, "gpu": torch.cuda.get_device_name(rank), "seed": SEED,
        "torch": torch.__version__, "cuda": torch.version.cuda, "nccl": torch.cuda.nccl.version(),
        "slice": SLICE, "synthetic": True, "plans": [], "passed": False,
    }
    try:
        require(dist.get_world_size() == 2 and dist.get_rank() == rank, "single-node TP2 required")
        if rank == 0:
            driver = Driver(binary, k.PAGES, k.PAGE, 2, k.CHUNK)
        exercise(Slice(k, rank), driver, report)
        if driver:
            driver.close()
            driver = None
        dist.barrier(device_ids=[rank])
        torch.cuda.synchronize()
        report["passed"] = True
    finally:
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        output = Path("results")
        output.mkdir(exist_ok=True)
        (output / f"hybrid-{rank}.json").write_text(json.dumps(report, indent=2))
        if driver:
            driver.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
