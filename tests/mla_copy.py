"""One synthetic V3 MLA layer behind the native tier or split Rattle host."""

import argparse
import json
import math
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
import select
import signal
import sys
from tempfile import TemporaryDirectory

import torch
from torch.profiler import ProfilerActivity, profile

from serving import pd_device, tier_device
from serving.driver import Row
from serving.mla import DEEPSEEK_V3, ProjectedMLA
from tests import pd_qwen, reactor, tier_qwen
from tests.gpu_checks import require
from tests.mla import DTYPE, PAGE, REFERENCE_SCALE, SEED, compare
from tests.mla_projected import CASES, dense, launch, reference
from tests.reactor_worker import child


def fixture():
    # Identical input and weight bytes for both pools and the private cold oracle.
    rng = torch.Generator().manual_seed(SEED)
    hidden = torch.randn((512, 7168), generator=rng).to(DTYPE)
    weights = {}
    for key, shape in DEEPSEEK_V3.weight_shapes().items():
        x = torch.randn(shape, generator=rng)
        weights[key] = (x / math.sqrt(shape[1]) if x.ndim == 2 else 1 + x / 8).to(DTYPE)
    return hidden, weights


class Probe:
    def __init__(self, hidden, weights, pages, width, samples):
        require(width == PAGE == 16, "wrong scheduler page width")
        self.stream = torch.cuda.current_stream()
        self.samples = samples
        self.hidden = hidden.cuda()
        self.layer = ProjectedMLA(DEEPSEEK_V3, {k: v.cuda() for k, v in weights.items()}, pages, width)
        self.cache = self.layer.paged.cache
        require(self.cache.shape == (pages, PAGE, 576), "expected one packed MLA plane")
        # Compile before RDY3. These launch samples are explicitly outside host timing.
        rows = [Row(1, 1, 0, [0], [1, 2])]
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            self.layer.forward(rows, self.hidden[1:3])
            torch.cuda.synchronize()
        self.warmup = launch(prof, 128, rows)
        self.cache.fill_(torch.nan)

    def forward(self, rows):
        # A wire row may also list reserved pages beyond this call's actual span.
        rows = [replace(r, pages=r.pages[:(r.start + len(r.tokens) + PAGE - 1) // PAGE]) for r in rows]
        ids = [t for r in rows for t in r.tokens]
        output = self.layer.forward(rows, self.hidden[ids])
        result = []
        for r, values in zip(rows, output.split([len(r.tokens) for r in rows]), strict=True):
            stop = r.start + len(r.tokens)
            # Read only the live prefix, even when the final physical page is partial.
            slots = [r.pages[i // PAGE] * PAGE + i % PAGE for i in range(stop)]
            kv = self.cache.view(-1, 576)[slots]
            self.samples[r.ticket] = (torch.cuda.current_device(), r.tokens, values.cpu(), kv.cpu())
            result.append(256 + values[-1, :256].argmax().item())
        return result


def device(mode, trace, capture):
    hidden, weights = fixture()
    samples, warmup = {}, {}

    def create(model, pages, width, limit):
        engine = Probe(hidden, weights, pages, width, samples)
        warmup[torch.cuda.current_device()] = engine.warmup
        return engine, (engine.cache,)

    with trace.open("w", encoding="utf-8") as log:
        if mode == "tier":
            tier_device.serve("v3-r1", log, factory=create)
        else:
            pd_device.serve("v3-r1", pd_device._Trace(log), factory=create)
    torch.save((samples, warmup), capture)


def requests(mode, port, report):
    base = list(range(1, 158))
    cases = report["requests"] = []
    for rid, label in enumerate(("cold", "overwrite", "append", "warm"), 1):
        prompt = base
        if label == "overwrite":
            prompt = list(range(32, 225))
        if label == "append":
            prompt = base + cases[0]["tokens"][:3] + [240, 241]
        record = pd_qwen.stream(port, rid, label, prompt, 8)
        require(len(record["tokens"]) == 8, "short proxy stream")
        cases.append(record)
        if mode == "tier":
            record["idle"] = tier_qwen.drop(port)
        else:
            record["idle"] = reactor.wait_metrics(port, **reactor.IDLE)
    report["final"] = reactor.wait_metrics(port, **reactor.IDLE, terminals=4, stale=0)
    require(cases[0]["tokens"] == cases[3]["tokens"], "cold and warm proxy IDs differ")
    require(reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}, "drain failed")


def exact(actual, expected):
    for part in (slice(0, 512), slice(512, 576)):
        a, b = actual[:, part], expected[:, part]
        require(torch.equal(a.view(torch.int16), b.view(torch.int16)), f"changed MLA bytes {part}")


@torch.inference_mode()
def verify(mode, batches, capture, report):
    samples, report["warmup_only"] = torch.load(capture, map_location="cpu", weights_only=True)
    validator = tier_qwen if mode == "tier" else pd_qwen
    validator.overlap(batches, True)  # Check lane, device, stage names and time ordering.
    hidden, w = fixture()
    hidden = hidden.cuda()
    w = {k: v.cuda() for k, v in w.items()}
    steps = {r: [] for r in range(1, 5)}
    last, seen = 0, set()
    for batch in sorted(batches, key=lambda b: b["host_start_ns"]):
        require(last <= batch["host_start_ns"] and len(batch["rows"]) == 1, "unexpected concurrent work")
        last = batch["host_end_ns"]
        row, = batch["rows"]
        ticket = row["ticket"]
        require(ticket > 0 and ticket not in seen, "invalid ticket")
        seen.add(ticket)
        steps[row["rid"]].append((batch["lane"], row))

    if mode == "tier":
        def slots(rid, lane):
            return {r["gpu"] for name, r in steps[rid] if name == lane}

        require(slots(3, "restore") <= slots(1, "spill") & slots(2, "spill"), "missing physical overwrite")
        require(report["final"]["dma"] == 0 and report["final"]["restores"] == 19, "bad restore count")
    else:
        require(report["final"]["hits"] == 304, "bad split hit count")
        require([(r["start"], r["count"]) for lane, r in steps[1] if lane == "pd"]
                == [(0, 128), (128, 29)], "missing prefill chunk transfer")
        require(any(lane == "dp" and (r["start"], r["count"]) == (144, 16)
                    for lane, r in steps[1]), "no decode-completed page returned")

    donor = None
    for request, start in zip(report["requests"], (0, 0, 160, 144), strict=True):
        rid = request["rid"]
        prompt = request["prompt"]
        history = prompt + request["tokens"][:-1]
        parts = reference(hidden[history], range(len(history)), DEEPSEEK_V3, CASES["v3-r1"][2], w)
        target = dense(parts, 0, DEEPSEEK_V3, REFERENCE_SCALE, w)
        kv_ref = torch.cat(parts[2:], -1)
        ops = steps[rid]
        if mode == "tier":
            require(sum(lane == "restore" for lane, _ in ops) * PAGE == start, "missing tier read")
        pos, previous, tokens = start, None, []
        checks = request["checks"] = []
        for lane, row in ops:
            if lane not in ("compute", "prefill", "decode"):
                continue
            n = row["count"]
            require(row["start"] == pos and n > 0, "skipped compute span")
            expected_lane = "compute" if mode == "tier" else ("prefill" if pos < len(prompt) else "decode")
            require(lane == expected_lane, "incorrect compute owner")
            device_id, ids, values, kv = samples.pop(row["ticket"])
            end = pos + n
            require(device_id == int(lane == "decode") and ids == history[pos:end], "wrong device or tokens")
            if previous is not None:
                exact(kv[:pos], previous)
            elif start:
                exact(kv[:start], donor[:start])
            checks.append({
                "ticket": row["ticket"], "lane": lane, "start": pos, "count": n,
                "output": compare("output", values.cuda(), target[pos:end]),
                "latent": compare("latent", kv[:, :512].cuda(), kv_ref[:end, :512]),
                "rotary": compare("rotary", kv[:, 512:].cuda(), kv_ref[:end, 512:]),
            })
            if end >= len(prompt):
                tokens.append(256 + values[-1, :256].argmax().item())
            pos, previous = end, kv
        require(pos == len(history) and tokens == request["tokens"], "unmatched published result")
        if rid == 1:
            donor = previous
    require(not samples, "unacknowledged compute tickets")
    torch.cuda.synchronize()
    report["exact_reused_tokens"] = [160, 144]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("tier", "split"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    trace = args.out.with_suffix(".trace.jsonl")
    report = dict(passed=False, mode=args.mode, seed=SEED, flashinfer=version("flashinfer-python"),
                  trace=trace.name, scope="One BF16 V3 MLA layer, synthetic weights, proxy IDs, instrumented")

    def deadline(_signum, _frame):
        raise TimeoutError("MLA copy validation exceeded 510 seconds")

    previous = signal.signal(signal.SIGALRM, deadline)
    try:
        signal.alarm(510)
        require(report["flashinfer"].split("+")[0] == "0.5.3", "requires FlashInfer 0.5.3")
        count = 3 if args.mode == "tier" else 4
        switch = "--serve-hicache" if args.mode == "tier" else "--serve-pd-eager"
        report["host_mode"] = switch
        reactor.TIMEOUT = 485
        with TemporaryDirectory() as tmp:
            capture = Path(tmp) / "snapshots.pt"
            with child(sys.executable, "-B", "-m", "tests.mla_copy", "_device",
                       args.mode, trace, capture) as worker:
                require(select.select([worker.stdout], [], [], reactor.TIMEOUT)[0], "no worker startup")
                tag, *ports = worker.stdout.readline(128).decode().split()
                require(tag == "DEVICE" and len(ports) == len(set(ports)) == count, "bad worker lanes")
                with child(args.binary.resolve(), switch, "0", *ports, "--kv-events") as host:
                    port = reactor.listen_port(host.stdout)
                    reactor.TIMEOUT = 60
                    requests(args.mode, port, report)
            verify(args.mode, [json.loads(x) for x in trace.read_text().splitlines()], capture, report)
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if sys.argv[1:2] == ["_device"]:
        device(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        main()
