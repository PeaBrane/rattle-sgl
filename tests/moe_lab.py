"""TP2 block parity. The scheduler and checked gate drive one native executor."""

import hashlib
import json
import math
import subprocess
import sys
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from protocols.ranks.adapter import Leader, Plan
from tests.fixtures.driver import Driver

SEED = 20261226
BF = torch.bfloat16


def require(condition, message):
    if not condition:
        raise AssertionError(message)


@dataclass(frozen=True)
class Layout:
    width: int
    inner: int
    experts: int = 0  # Zero selects an ordinary dense FFN.
    topk: int = 0
    activation: str = "swiglu"
    score: str = "softmax"
    groups: int = 1
    keep: int = 1
    correction: bool = False
    renorm: bool = True
    scale: float = 1.0
    shared: int = 0
    shared_gate: bool = False


def cases():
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
    # Recreate full matrices from the global element number. No shard or
    # routing information from the native worker is needed by the oracle.
    def matrix(rows, cols, key):
        x = torch.arange(rows * cols, dtype=torch.int32, device="cuda")
        x.add_(SEED + 1000003 * key)
        for _ in range(2):
            x.bitwise_xor_((x >> 16).bitwise_and_(65535)).mul_(0x45D9F3B)
        scale = math.sqrt(3 / cols) / 128
        return x.bitwise_and_(255).float().sub_(127.5).mul_(scale).view(rows, cols).bfloat16()

    fields = 2 if cfg.activation == "swiglu" else 1
    return matrix(fields * inner, cfg.width, 2 * index), matrix(cfg.width, inner, 2 * index + 1)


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


def route_oracle(cfg, x):
    width = cfg.experts // cfg.groups
    bias = [0.] * cfg.experts
    if cfg.correction:
        bias[2] = 0.48
    ids, weights = [], []
    for row in x[:, :cfg.experts].double().tolist():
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


def check_routes(cfg, x, observation):
    if not cfg.experts:
        require(observation["ids"] == observation["weights"] == [[] for _ in x], "dense layer routed")
        return None, None, 0.0
    ids, weights = route_oracle(cfg, x)
    require(observation["ids"] == ids.tolist(), "ordered routing mismatch")
    actual = torch.tensor(observation["weights"], device="cuda", dtype=torch.float32)
    torch.testing.assert_close(actual, weights, atol=1e-7, rtol=1e-5)
    return ids, weights, (actual - weights).abs().max().item()


def error(actual, expected):
    diff = actual.float() - expected
    rel = (diff.norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-8)).max().item()
    require(rel <= 0.04, f"unsharded FP32 mismatch {rel}")
    return dict(max_rel_l2=rel, max_abs=diff.abs().max().item())


def reference(cfg, x, ids, weights, gate=None):
    def full(rows, inner, index):
        up, down = matrices(cfg, inner, index)
        h = rows.float() @ up.float().T
        if cfg.activation == "swiglu":
            h = h[:, :inner] * h[:, :inner].sigmoid() * h[:, inner:]
        else:
            h = h.clamp_min(0).square()
        return h @ down.float().T

    if ids is None:
        return full(x, cfg.inner, 0), None
    slots = torch.empty(len(x), cfg.topk, cfg.width, dtype=torch.float32, device="cuda")
    for index in ids.unique().tolist():
        rows, cols = torch.where(ids == index)
        slots[rows, cols] = full(x[rows], cfg.inner, index)
    target = (weights[:, :, None] * slots).sum(1)
    if cfg.shared:
        common = full(x, cfg.shared, cfg.experts)
        if cfg.shared_gate:
            common *= (x.float() @ gate.float().T).sigmoid()
        target += common
    return target, slots


class Probe:
    def __init__(self, child):
        self.child = child

    def send(self, message, *tensors):
        self.child.stdin.write((json.dumps(message) + "\n").encode())
        for t in tensors:
            if t is not None:
                require(t.dtype == BF and t.is_contiguous(), "expected BF16 input")
                self.child.stdin.write(t.cpu().view(torch.int16).numpy().tobytes())
        self.child.stdin.flush()

    def receive(self):
        message = self.child.stdout.readline()
        require(message, f"native expert probe exited ({self.child.poll()})")
        return json.loads(message)

    def tensor(self, *shape):
        n = math.prod(shape) * 2
        raw = bytearray(self.child.stdout.read(n))
        require(len(raw) == n, "truncated expert output")
        return torch.frombuffer(raw, dtype=BF).view(shape).cuda()

    def stage(self, index, cancel=None):
        self.send({"launch": index})
        require(self.receive() == {"posted": index}, "collective not posted")
        if cancel is not None:
            cancel()
        self.send({"drain": index})
        receipt = self.receive()
        require(receipt["stage"] == index, "wrong collective drained")
        return receipt


@contextmanager
def native(executor):
    torch.backends.cuda.matmul.allow_tf32 = False
    with subprocess.Popen([Path(executor).resolve(), "--probe", "experts"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        yield Probe(child)
        child.stdin.close()
        require(child.wait() == 0, "native expert probe failed")


def tag(descriptor):
    data = json.dumps(descriptor, separators=(",", ":"), sort_keys=True).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big") or 1


def exercise(driver, leader, probe, name, cfg, reports):
    table = embeddings(cfg)
    gate = noise(2000, 1, cfg.width).mul_(cfg.width**-0.5) if cfg.shared_gate else None
    prefix = list(range(128))
    prompts = {i: prefix + list(range(128 + i * 20, 147 + i * 20)) for i in (1, 2, 3)}
    last = {}
    for rids, start, length, abort in [([1], 0, 128, True), ([1], 0, 128, False),
                                        ([1], 128, 19, False), ([1], 147, 1, False),
                                        ([2, 3], 128, 19, False), ([2, 3], 147, 1, False)]:
        if not start or (len(rids) == 2 and start == 128):
            for rid in rids:
                require(driver.submit(rid, prompts[rid], 2), "admission failed")
        rows = driver.plan()
        require([r.rid for r in rows] == rids, "batch mismatch")
        for row in rows:
            expected = prompts[row.rid][start:start + length] if start < 147 else [last[row.rid]]
            require(row.start == start and row.tokens == expected, "wrong scheduler input")
        x = table[[v for row in rows for v in row.tokens]]
        probe.send(dict(mode="tp", case=name, sizes=[length] * len(rows)), x, gate)
        observed = probe.receive()
        ids, weights, weight_error = check_routes(cfg, x, observed)
        record = dict(case=name, shape=list(x.shape), start=start, rows=[asdict(r) for r in rows])
        plan = Plan(1, len(reports[0]["plans"]) + 1, tag([SEED, record, observed]), 1)
        pins = driver.stats()["pinned"]
        require(pins and leader.propose(plan), "missing pins or plan rejection")
        for rank in range(2):
            require(leader.ready(plan, rank), "rank not ready")
        for rank in range(2):
            require(leader.launch(plan, rank, 0), "missing collective grant")

        def cancel():
            require(leader.cancel(plan), "cancel refused")
            for rid in rids:
                require(driver.cancel(rid), "request cancellation refused")
            require(driver.stats()["pinned"] == pins, "early cancellation release")

        result = probe.stage(0, cancel if abort else None)
        outputs = [probe.tensor(*x.shape) for _ in range(2)]
        require(result["bytes"] == x.numel() * 2, "bad all-reduce payload")
        require(torch.equal(*outputs), "unequal rank sums")
        require(outputs[0].view(len(rows), length, -1)[:, -1, :256].argmax(-1).tolist()
                == result["tokens"], "incorrect fixture predictions")
        for rank in range(2):
            require(leader.done(plan, rank, 0), "collective not acknowledged")
        decision = leader.finish(plan)
        require(decision == ("abort" if abort else "commit"), "unexpected TP decision")
        require(driver.stats()["pinned"] == pins, "lost pins before completion")
        events = driver.complete(rows, result["tokens"])
        require([e.rid for e in events] == rids, "wrong publication recipients")
        for rank in range(2):
            require(leader.release(plan, rank), "release refused")
        record.update(decision=decision, plan=asdict(plan), payload=result["bytes"],
                      events=[asdict(e) for e in events])
        target, _ = reference(cfg, x, ids, weights, gate)
        for output, report in zip(outputs, reports, strict=True):
            report["plans"].append(dict(record, metrics=dict(error(output, target), weight_abs=weight_error)))
        if abort:
            require(all(e.reason == "cancelled" and e.token is None for e in events), "leaked token")
            require(not any(driver.stats()[k] for k in ("active", "pinned", "committed", "cached")),
                    "cancelled pages leaked")
            continue
        if not start and cfg.experts:
            first = ids[0].tolist()
            if cfg.correction:
                require(2 in first, "bias did not affect the selected experts")
            if name == "v3_moe_bf16":
                require(128 not in first, "singleton group escaped the top-two filter")
                second = ids[1].tolist()
                require(2 in second and all(i < 128 for i in second), "biased group probe failed")
            if name == "policy_probe":
                require(32 in first and 64 not in first, "group maximum probe failed")
        for event, token in zip(events, result["tokens"], strict=True):
            require(event.token == (token if start >= 128 else None)
                    and event.finished == (start == 147), "incorrect publication")
            last[event.rid] = event.token


def save(mode, reports):
    folder = Path("results")
    folder.mkdir(exist_ok=True)
    for rank, report in enumerate(reports):
        report.update(rank=rank, passed=True, synthetic=True, seed=SEED, backend="sgl-executor")
        (folder / f"{mode}-{rank}.json").write_text(json.dumps(report, allow_nan=False, indent=2))


@torch.no_grad()
def main(binary, controller, executor, *selected):
    available = cases()
    chosen = {key: available[key] for key in selected or available}
    reports = [dict(cases={k: asdict(v) for k, v in chosen.items()}, plans=[], scheduler={})
               for _ in range(2)]
    with (closing(Driver(binary, 64, 16, 2, 128)) as driver, Leader(controller) as leader,
          native(executor) as probe):
        for name, cfg in chosen.items():
            before = driver.stats()["hits"]
            exercise(driver, leader, probe, name, cfg, reports)
            stats = driver.stats()
            require(stats["hits"] - before == 256, "missing fork hits")
            require(not any(stats[k] for k in ("active", "pinned", "waiting", "committed")),
                    "unretired pages")
            require(driver.flush(), "flush failed")
            for report in reports:
                report["scheduler"][name] = stats
    save("moe", reports)


if __name__ == "__main__":
    main(*sys.argv[1:])
