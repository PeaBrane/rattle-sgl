"""One native V3 attention layer behind the Rattle tier and PD hosts."""

import argparse
import json
import math
import select
import signal
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tests import reactor
from tests.gpu_checks import gpu_report, require
from tests.mla import DTYPE, PAGE, REFERENCE_SCALE, SEED, compare, packed_command, result
from tests.mla_projected import CASES, dense, reference
from tests.reactor_worker import child, sample

V3, ROPE = CASES["v3-r1"]


def fixture():
    # Both device pools and the oracle receive identical input and weight bytes.
    rng = torch.Generator().manual_seed(SEED)
    hidden = torch.randn((512, V3.hidden), generator=rng).to(DTYPE)
    weights = {}
    for key, shape in V3.weight_shapes().items():
        x = torch.randn(shape, generator=rng)
        weights[key] = (x / math.sqrt(shape[1]) if x.ndim == 2 else 1 + x / 8).to(DTYPE)
    return hidden, weights


def requests(mode, port, report, trace):
    base = list(range(1, 158))
    cases = report["requests"] = []
    offset = 0
    for rid, label in enumerate(("cold", "overwrite", "append", "warm"), 1):
        prompt = base
        if label == "overwrite":
            prompt = list(range(32, 225))
        if label == "append":
            prompt = base + cases[0]["tokens"][:3] + [240, 241]
        tokens = sample(port, rid, prompt, 8)
        if mode == "tier":
            idle = reactor.wait_metrics(port, **reactor.IDLE, dma=0)
            require(reactor.request_json(port, "POST", "/drop_gpu") == {"dropped": True},
                    "GPU cache drop refused")
            require(reactor.request_json(port, "GET", "/cache") == [], "GPU pages retained")
        else:
            idle = reactor.wait_metrics(port, **reactor.IDLE)
        # Each operation is logged synchronously before acknowledgement.
        events = trace.read_text().splitlines()
        cases.append(dict(rid=rid, case=label, prompt=prompt, tokens=tokens, idle=idle,
                          events=[json.loads(line) for line in events[offset:]]))
        offset = len(events)
    report["final"] = reactor.wait_metrics(port, **reactor.IDLE, terminals=4, stale=0)
    require(cases[0]["tokens"] == cases[3]["tokens"], "cold and warm proxy IDs differ")
    require(reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}, "drain failed")


def exact(actual, expected):
    for part in (slice(0, 512), slice(512, 576)):
        a, b = actual[:, part], expected[:, part]
        require(torch.equal(a.view(torch.int16), b.view(torch.int16)), f"changed MLA bytes {part}")


@torch.inference_mode()
def verify(mode, directory, report, hidden, weights):
    cases = report["requests"]

    def transfers(i, lane):
        return [e for e in cases[i]["events"] if e["lane"] == lane]

    if mode == "tier":
        def slots(i, lane):
            return {gpu for op in transfers(i, lane) for gpu, _ in op["pages"]}

        require(slots(2, "restore") <= slots(0, "spill") & slots(1, "spill"), "missing physical overwrite")
        require(report["final"]["dma"] == 0 and report["final"]["restores"] == 19, "bad restore count")
    else:
        require(report["final"]["hits"] == 304, "bad split hit count")
        spans = [sum(n for _, n in op["ranges"]) for op in transfers(0, "pd")]
        require(spans == [128, 29], "missing prefill chunk transfer")
        completed = transfers(0, "compute")[-1]["pages"][9] * PAGE
        require(any([completed, PAGE] in op["ranges"] for op in transfers(0, "dp")),
                "no decode-completed page returned")

    hidden = hidden.cuda()
    w = {k: v.cuda() for k, v in weights.items()}
    donor = None
    seen = set()
    for request, start in zip(cases, (0, 0, 160, 144), strict=True):
        rid, prompt = request["rid"], request["prompt"]
        history = prompt + request["tokens"][:-1]
        parts = reference(hidden[history], range(len(history)), V3, ROPE, w)
        target = dense(parts, 0, V3, REFERENCE_SCALE, w)
        kv_ref = torch.cat(parts[2:], -1)
        if mode == "tier":
            restored = sum(len(op["pages"]) for op in transfers(rid - 1, "restore"))
            require(restored * PAGE == start, "missing tier read")
        pos, previous, tokens = start, None, []
        checks = request["checks"] = []
        for row in transfers(rid - 1, "compute"):
            ticket, n = row["ticket"], len(row["tokens"])
            require(ticket > 0 and ticket not in seen and row["rid"] == rid, "invalid ticket")
            seen.add(ticket)
            require(row["start"] == pos and n > 0, "skipped compute span")
            expected_device = int(mode == "split" and pos >= len(prompt))
            require(row["device"] == expected_device, "incorrect compute owner")
            end = pos + n
            require(row["tokens"] == history[pos:end], "wrong input IDs")
            capture = directory / str(ticket)
            values = result(capture, "output", (n, V3.hidden))
            kv = result(capture, "cache", (end, 576))
            if previous is not None:
                exact(kv[:pos], previous)
            elif start:
                exact(kv[:start], donor[:start])
            checks.append({
                "ticket": ticket, "device": row["device"], "start": pos, "count": n,
                "output": compare("output", values, target[pos:end]),
                "latent": compare("latent", kv[:, :512], kv_ref[:end, :512]),
                "rotary": compare("rotary", kv[:, 512:], kv_ref[:end, 512:]),
            })
            if end >= len(prompt):
                tokens.append(256 + values[-1, :256].argmax().item())
            pos, previous = end, kv
        require(pos == len(history) and tokens == request["tokens"], "unmatched published result")
        if rid == 1:
            donor = previous
    require({int(p.name) for p in directory.iterdir() if p.is_dir()} == seen,
            "unacknowledged compute tickets")
    report["exact_reused_tokens"] = [160, 144]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("tier", "split"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--worker")
    args = parser.parse_args()
    report = dict(passed=False, mode=args.mode, seed=SEED, backend="native",
                  scope="One BF16 V3 MLA layer, synthetic weights, proxy IDs")

    def deadline(_signum, _frame):
        raise TimeoutError("MLA copy validation exceeded 510 seconds")

    previous = signal.signal(signal.SIGALRM, deadline)
    try:
        signal.alarm(510)
        with gpu_report(args.out, report), TemporaryDirectory() as tmp:
            directory = Path(tmp)
            count = 3 if args.mode == "tier" else 4
            switch = "--serve-hicache" if args.mode == "tier" else "--serve-pd-eager"
            report["host_mode"] = switch
            reactor.TIMEOUT = 485
            hidden, weights = fixture()
            cmd = packed_command(args.worker, directory, args.mode, {"hidden": hidden, **weights})
            with child(*cmd) as worker:
                require(select.select([worker.stdout], [], [], reactor.TIMEOUT)[0], "no worker startup")
                tag, *ports = worker.stdout.readline(128).decode().split()
                require(tag == "DEVICE" and len(ports) == len(set(ports)) == count, "bad worker lanes")
                with child(args.binary.resolve(), switch, "0", *ports, "--kv-events") as host:
                    port = reactor.listen_port(host.stdout)
                    reactor.TIMEOUT = 60
                    requests(args.mode, port, report, directory / "events.jsonl")
            verify(args.mode, directory, report, hidden, weights)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    main()
