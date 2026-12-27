"""Real device adapter over the same nonblocking loopback wire as the fault suite."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys

from . import reactor


@contextmanager
def child(*cmd):
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, bufsize=0)
    try:
        yield proc
        assert proc.wait(timeout=10) == 0, cmd[0]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        proc.stdout.close()


def sample(port, rid, prompt, count):
    output = []
    with reactor.generate(port, rid, prompt, count) as stream:
        for _ in range(count):
            frame = reactor.read_event(stream)
            assert frame["id"] == rid
            output.append(frame["token"])
        reactor.finish(stream, rid, "length")
    return output


def reference(model):
    if model == "mock":
        return list(range(133)), reactor.expected_tokens
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    hf = AutoModelForCausalLM.from_pretrained(
        model, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).cuda().eval()

    @torch.inference_mode()
    def oracle(prompt, count):
        tokens = list(prompt)
        for _ in range(count):
            inputs = torch.tensor([tokens], device="cuda")
            logits = hf(inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
            tokens.append(logits.argmax().item())
        return tokens[len(prompt):]

    return tokenizer.encode(" red blue green" * 50, add_special_tokens=False), oracle


def run(binary, model):
    reactor.TIMEOUT = 500
    prompt, oracle = reference(model)
    assert len(prompt) > 128
    expected = oracle(prompt, 6)
    with child(sys.executable, "-m", "serving.compute_worker", "--model", model) as worker:
        worker_port = reactor.listen_port(worker.stdout, b"DEVICE")
        with child(binary, "--serve", "0", str(worker_port)) as host:
            port = reactor.listen_port(host.stdout)
            reactor.TIMEOUT = 125
            with reactor.generate(port, 1, [151936], 1, status=400):
                pass
            cold = sample(port, 2, prompt, 6)
            assert cold == expected, (cold, expected)
            first = reactor.wait_metrics(port, **reactor.IDLE, hits=0)
            warm = sample(port, 3, prompt, 6)
            assert warm == expected, (warm, expected)
            final = reactor.wait_metrics(port, **reactor.IDLE, terminals=2)
            assert final["hits"] >= 128, final
            reactor.request_json(port, "POST", "/drain", status=202)
    report = dict(model="mock" if model == "mock" else "Qwen3-0.6B", prompt=len(prompt),
                  reference=expected, cold=cold, warm=warm, before=first, after=final)
    if model != "mock":
        Path("results/reactor.json").write_text(json.dumps(report))
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", default="mock")
    args = parser.parse_args()
    run(args.binary.resolve(), args.model)
