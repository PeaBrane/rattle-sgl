"""GPU-only smoke of Dynamo Rust HTTP, the checked token host and a Qwen worker."""

import argparse
from contextlib import closing
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
import sys
from time import monotonic, sleep

from tests import reactor
from tests.native_frontend import process
from tests.reactor_worker import child, reference

MODEL = "Qwen3-0.6B"


def ready(port, frontend):
    deadline = monotonic() + 15
    while True:
        try:
            models = reactor.request_json(port, "GET", "/v1/models")
            assert models["data"][0]["id"] == MODEL, models
            return
        except ConnectionRefusedError:
            assert frontend.poll() is None and monotonic() < deadline
            sleep(0.05)


def post(port, endpoint, **payload):
    with closing(HTTPConnection(reactor.HOST, port, timeout=125)) as client:
        body = json.dumps({"model": MODEL, "temperature": 0, **payload})
        client.request("POST", endpoint, body, {"Content-Type": "application/json"})
        with client.getresponse() as response:
            assert response.status == 200, (response.status, response.read(1024))
            if not payload.get("stream"):
                return json.load(response)
            parts = []
            finished = False
            while (event := reactor.read_event(response)) is not None:
                assert not finished and "error" not in event, event
                choice = event["choices"][0]
                parts.append(choice["text"])
                if choice.get("finish_reason"):
                    assert choice["finish_reason"] == "length", choice
                    finished = True
            assert finished and response.read() == b""
            return "".join(parts)


def verify(port, host, prompt, expected):
    path = "/v1/completions"
    cold = post(port, path, prompt=prompt, max_tokens=6)
    assert cold["choices"][0]["text"] == expected, (cold, expected)
    assert cold["usage"]["completion_tokens"] == 6, cold
    before = reactor.wait_metrics(host, **reactor.IDLE, terminals=1, hits=0)

    shown = post(port, path, prompt=" red blue green" * 50, max_tokens=6, stream=True)
    assert shown == expected, (shown, expected)
    after = reactor.wait_metrics(host, **reactor.IDLE, terminals=2, hits=144)
    report = dict(cold=cold["choices"][0]["text"], warm=shown, oracle=expected,
                  before=before, after=after)
    print("Qwen greedy comparison", json.dumps(report), flush=True)

    answer = post(port, "/v1/chat/completions", max_tokens=64,
                  messages=[{"role": "user", "content": "What is 17 + 26? Answer briefly. /no_think"}])
    message = answer["choices"][0]["message"]["content"]
    assert isinstance(message, str) and message.strip(), answer
    report["chat"] = answer
    report["final"] = reactor.wait_metrics(host, **reactor.IDLE, terminals=3)
    print("Qwen chat", json.dumps({"message": message, "final": report["final"]}), flush=True)
    return report


def run(binary, frontend, model):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompt, oracle = reference(str(model))
    assert len(prompt) == 150
    expected = tokenizer.decode(oracle(prompt, 6), clean_up_tokenization_spaces=False)
    reactor.TIMEOUT = 500
    with child(sys.executable, "-m", "serving.compute_worker", "--model", str(model)) as worker:
        device = reactor.listen_port(worker.stdout, b"DEVICE")
        with child(binary, "--serve", "0", str(device)) as engine:
            host = reactor.listen_port(engine.stdout)
            reactor.TIMEOUT = 15
            with socket.socket() as reservation:
                reservation.bind((reactor.HOST, 0))
                port = reservation.getsockname()[1]
            with process(frontend, str(host), str(port), MODEL, str(model)) as server:
                ready(port, server)
                result = verify(port, host, prompt, expected)
            reactor.request_json(host, "POST", "/drain", status=202)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--frontend", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = run(args.binary.resolve(), args.frontend.resolve(), args.model.resolve())
    args.out.write_text(json.dumps(report, indent=2))
