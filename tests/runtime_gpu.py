"""Compare Qwen3 SGL3 and SGL2 to HF. --chat also accepts a PyTorch worker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import re
import select
import subprocess
import tempfile
from time import monotonic_ns

from tests import reactor
from tests.reactor_worker import child, reference, sample


def interrupt(port, prompt):
    with reactor.generate(port, 50, prompt, 128) as response:
        first = reactor.read_event(response)
        assert first["id"] == 50 and "token" in first
        assert reactor.request_json(port, "DELETE", "/generate/50") == {"cancelled": True}
        # Frames already committed to the socket can precede Stop.
        while (event := reactor.read_event(response)) is not None:
            assert event["id"] == 50
            if "token" not in event:
                assert event["finish_reason"] == "cancelled"
                assert reactor.read_event(response) is None
                return
        raise AssertionError("missing cancellation terminal")


def exercise(port, prompts):
    a, b, long, short = prompts
    cold = sample(port, 1, a, 12)
    before = reactor.wait_metrics(port, **reactor.IDLE, hits=0)
    warm = sample(port, 2, a, 12)
    after = reactor.wait_metrics(port, **reactor.IDLE)
    assert after["hits"] - before["hits"] == (len(a) - 1) // 16 * 16
    fork = sample(port, 3, b, 12)
    with ThreadPoolExecutor(4) as pool:
        work = [pool.submit(sample, port, i, prompt, 12)
                for i, prompt in enumerate([a, b, b, a], 4)]
        concurrent = [item.result() for item in work]
    interrupt(port, a)
    reactor.wait_metrics(port, **reactor.IDLE, cancelled=1)
    recovered = sample(port, 51, b, 12)
    latencies = []
    repeated = []
    for i in range(6):
        start = monotonic_ns()
        repeated.append(sample(port, 100 + i, prompts[i % 2], 12))
        latencies.append((monotonic_ns() - start) / 1e6)
    # Admit a cached one-token suffix after a long cold prefill is issued.
    # Both must preserve their own histories across every graph replay.
    with reactor.generate(port, 90, long, 12) as prefill:
        fast = sample(port, 91, short, 12)
        slow = []
        for _ in range(12):
            event = reactor.read_event(prefill)
            assert event["id"] == 90
            slow.append(event["token"])
        reactor.finish(prefill, 90, "length")
    metrics = reactor.wait_metrics(port, **reactor.IDLE, cancelled=1, terminals=17, stale=0)
    reactor.request_json(port, "POST", "/drain", status=202)
    return {"tokens": [cold, warm, fork, *concurrent, recovered, *repeated, slow, fast],
            "warm_request_ms": latencies, "metrics": metrics}


def chat_inputs(model):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    things = ("fawn bird fox frog leaf rock tree shrub snail caterpillar nest waterfall "
              "trail sign bench rainbow").split()
    prefix = "Here is my list of observations from a walk in the forest. " + " ".join(
        f"At the {n} meter mark I saw a {thing} near the creek."
        for n, thing in enumerate(things, 1))
    questions = [
        "Explain how a rainbow forms in three sentences.",
        "Write a Python function that checks whether a string is a palindrome.",
        "Traduisez en anglais : Le chat dort sur une chaise près de la fenêtre.",
        "How many minutes are there in 3 hours and 17 minutes? Explain.",
        "为什么天空是蓝色的？",
        "Suggest a simple lunch with rice, beans and tomatoes.",
        prefix + " What did I see at 6 meters? Quote the observation in full.",
        prefix + " Which three things did I see first? Quote all three observations.",
    ]
    return [tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False) for question in questions]


def chat_request(port, rid, prompt):
    ids = []
    with reactor.generate(port, rid, prompt, 16) as stream:
        while (event := reactor.read_event(stream)) is not None:
            assert event["id"] == rid
            if "token" in event:
                ids.append(event["token"])
                continue
            assert 0 < len(ids) <= 16
            assert event["finish_reason"] == ("length" if len(ids) == 16 else "stop")
            assert reactor.read_event(stream) is None
            return ids
    raise AssertionError("missing chat terminal")


def chat_replay(port, prompts, *, check_stop=False):
    tokens = []
    for wave, width in enumerate([1, 8, 8]):
        with ThreadPoolExecutor(width) as pool:
            jobs = [pool.submit(chat_request, port, wave * 100 + i, prompt)
                    for i, prompt in enumerate(prompts, 1)]
            tokens.extend(job.result() for job in jobs)
        if check_stop and wave == 0:
            interrupt(port, prompts[0])
            reactor.wait_metrics(port, **reactor.IDLE, terminals=len(prompts) + 1, cancelled=1)
    metrics = reactor.wait_metrics(port, **reactor.IDLE, terminals=len(tokens) + int(check_stop),
                                   cancelled=int(check_stop), stale=0)
    assert metrics["hits"] > 0 and metrics["max_batch"] > 1
    reactor.request_json(port, "POST", "/drain", status=202)
    return {"tokens": tokens, "metrics": metrics}


def arm(host, executor, model, prompts, log, *, native, pipeline, workload):
    args = [executor, "--model", model, "--mode", "pipeline" if pipeline else "compute"]
    if native:
        args.extend(["--backend", "native"])
    with ExitStack() as stack:
        worker = stack.enter_context(subprocess.Popen(
            args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, bufsize=0))
        stack.callback(worker.kill)
        target = reactor.listen_port(worker.stdout, b"DEVICE")
        flag = "--serve-pipeline" if pipeline else "--serve"
        with child(host, flag, "0", str(target)) as server:
            assert select.select([server.stdout], [], [], 300)[0], "startup timeout"
            result = workload(reactor.listen_port(server.stdout), prompts)
        assert worker.wait(timeout=20) == 0
    log.seek(0)
    records = [s for s in log.read().decode(errors="replace").splitlines()
               if s.startswith(("native receipts ", "pipeline submissions=", "device receipts "))]
    result["receipts"] = records
    counts = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", " ".join(records))}
    if pipeline:
        assert counts["submissions"] == counts["fences"] > 0
        result["peak_pending"] = counts["peak_pending"]
    if native:
        assert all(counts[k] > 0 for k in ["gemms", "kernels", "captures", "replays"])
        if pipeline:
            assert counts["batches"] == counts["submissions"] == counts["fences"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--executor", type=Path, help="also check PyTorch (required for stress)")
    parser.add_argument("--chat", action="store_true", help="chat replay instead of the stress probe")
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("this probe requires assertions")
    if not args.chat and not args.executor:
        parser.error("the stress probe needs --executor")
    model = str(args.model.resolve(strict=True))
    reactor.TIMEOUT = 30
    if args.chat:
        prompts = chat_inputs(model)
        report = {"lengths": list(map(len, prompts))}
        for attention in ("eager", "sdpa"):
            _, oracle = reference(model, attention=attention)
            report[attention] = [oracle(p, 16, eos=(151643, 151645)) for p in prompts]
            del oracle
        workload = partial(chat_replay, check_stop=args.executor is not None)
        run(args, model, prompts, report, report["eager"] * 3, workload)
        return
    a, oracle = reference(model)
    assert len(a) > 128
    b = a[:128] + a[:3][::-1] * 7
    prompts = [a, b, a[:3][::-1] * 187, a[:145]]
    reference_tokens = [oracle(p, 12) for p in prompts]
    x, y, slow, fast = reference_tokens
    assert x != y and slow != fast
    report = {"reference": reference_tokens, "lengths": list(map(len, prompts))}
    del oracle
    expected = [x, x, y, x, y, y, x, y] + [x, y] * 3 + [slow, fast]
    run(args, model, prompts, report, expected, exercise)


def run(args, model, prompts, report, expected, workload):
    names = ("native_serial", "native") if args.chat else ("native",)
    if args.executor:
        names += ("serial", "pipeline")
    pipelines = {"native", "pipeline"}
    for name in names:
        print("Starting", name, flush=True)
        native = name in {"native", "native_serial"}
        worker = args.native if native else args.executor
        with tempfile.TemporaryFile() as log:
            try:
                result = arm(args.binary.resolve(), worker.resolve(), model, prompts, log,
                             native=native, pipeline=name in pipelines, workload=workload)
            except Exception:
                log.seek(0)
                print(log.read()[-3000:].decode(errors="replace"), flush=True)
                raise
        report[name] = result
        result["matches"] = [a == b for a, b in zip(result["tokens"], expected, strict=True)]
        args.out.write_text(json.dumps(report, indent=2))
        print(name, result["matches"], result["receipts"], flush=True)
    if args.chat:
        assert report["eager"] == report["sdpa"]
    assert all(all(report[name]["matches"]) for name in names)
    assert all(report[name]["peak_pending"] == 2 for name in names if name in pipelines)


if __name__ == "__main__":
    main()
