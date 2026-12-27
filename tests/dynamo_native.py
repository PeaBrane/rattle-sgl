"""Linux integration of the native worker with Dynamo's unmodified frontend."""
import argparse
from contextlib import ExitStack, closing
from http.client import HTTPConnection
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep

from tests import reactor
from tests.native_frontend import fixture, process, start_client
from tests.reactor_worker import sample


def assets(folder):
    folder.mkdir()
    fixture(folder)
    (folder / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "vocab_size": 128,
        "bos_token_id": 2, "eos_token_id": 3, "max_position_embeddings": 1152,
        "num_hidden_layers": 1, "num_attention_heads": 1, "hidden_size": 64,
    }))
    config = folder / "tokenizer_config.json"
    config.write_text(json.dumps({
        **json.loads(config.read_text()), "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "\x02", "eos_token": "\x03",
    }))


def wait_for(port, path, processes, check):
    deadline = monotonic() + 70
    while monotonic() < deadline:
        assert all(p.poll() is None for p in processes), "service exited"
        try:
            with closing(HTTPConnection(reactor.HOST, port, timeout=3)) as connection:
                connection.request("GET", path)
                with connection.getresponse() as response:
                    body = response.read().decode()
                    if response.status == 200 and check(body):
                        return body
        except (ConnectionError, TimeoutError):
            pass
        sleep(0.2)
    raise TimeoutError(path)


def check(port, host, metrics, processes, model, held, release):
    name = "mock" if model is None else model.name
    models = wait_for(port, "/v1/models", processes, lambda body: any(
        m["id"] == name for m in json.loads(body)["data"]
    ))
    print("Discovered", models[:256], flush=True)
    text = "The capital of Italy is Rome. The capital of Japan is Tokyo. The capital of France is"
    if model is None:
        prompt = list(text.encode())
        expected = bytes(reactor.expected_tokens(prompt, 8)).decode()
    else:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
        prompt = tokenizer.encode(text, add_special_tokens=False).ids
        expected = tokenizer.decode(sample(host, 100000, prompt, 8))
        assert expected.strip().startswith("Paris"), expected
    payload = dict(model=name, prompt=text, max_tokens=8)
    with start_client(port, **payload) as conn:
        with conn.getresponse() as response:
            result = json.load(response)
            assert response.status == 200, result
            assert result["choices"][0]["text"] == expected, result
            assert result["usage"]["prompt_tokens"] == len(prompt), result
            assert result["usage"]["completion_tokens"] == 8, result
    before = reactor.wait_metrics(host, **reactor.IDLE)
    with start_client(port, **payload, stream=True,
                      stream_options={"include_usage": True}) as conn:
        with conn.getresponse() as response:
            assert response.status == 200, response.read()
            parts = []
            ends = []
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                if line[5:].strip() == b"[DONE]":
                    break
                event = json.loads(line[5:])
                for choice in event["choices"]:
                    parts.append(choice.get("text", ""))
                    if choice.get("finish_reason"):
                        ends.append(choice["finish_reason"])
            else:
                raise AssertionError("missing SSE terminator")
            assert "".join(parts) == expected and ends == ["length"], (parts, ends)
    after = reactor.wait_metrics(host, **reactor.IDLE)
    assert after["hits"] - before["hits"] == (len(prompt) - 1) // 16 * 16 > 0, after
    print("Matched completions", expected, before, after, flush=True)
    wait_for(metrics, "/metrics", processes, lambda body: any(
        line.startswith("dynamo_component_total_blocks{") and float(line.split()[-1]) == 256
        for line in body.splitlines()
    ))

    def observed(kind):
        def applied(body):
            return any(line.startswith("dynamo_component_kv_cache_events_applied{")
                       and f'event_type="{kind}"' in line and 'status="ok"' in line
                       and float(line.split()[-1]) > 0 for line in body.splitlines())
        wait_for(port, "/metrics", processes, applied)
        print("Dynamo frontend applied", kind, flush=True)

    observed("stored")
    messages = [{"role": "user", "content": "One"}, {"role": "assistant", "content": "Two"},
                {"role": "user", "content": "Three"}]
    with start_client(port, model=name, messages=messages, max_tokens=8) as conn:
        with conn.getresponse() as response:
            reply = json.load(response)
            assert response.status == 200, reply
            answer = reply["choices"][0]["message"]["content"]
            assert answer, reply
            if model is None:
                rendered = list(b"user=One|assistant=Two|user=Three|assistant=")
                assert answer == bytes(reactor.expected_tokens(rendered, 8)).decode(), reply
    with start_client(port, **payload, temperature=0.8) as conn:
        with conn.getresponse() as response:
            assert response.status >= 400, response.read()
    print("Chat and sampling rejection passed", flush=True)
    if model is not None:
        reactor.wait_metrics(host, **reactor.IDLE)
        return
    with start_client(port, prompt="hold this reply", max_tokens=64, stream=True) as conn:
        with conn.getresponse() as response:
            assert response.status == 200, response.read()
            assert next(line for line in response if line.startswith(b"data:"))
            assert held.wait(timeout=5)
    try:
        reactor.wait_metrics(host, cancelled=after["cancelled"] + 1, inflight=1, pinned=1)
    finally:
        release.set()
    reactor.wait_metrics(host, **reactor.IDLE)
    with start_client(port, prompt=text, max_tokens=8) as conn:
        with conn.getresponse() as response:
            assert json.load(response)["choices"][0]["text"] == expected
    print("Dynamo disconnect, late completion and recovery passed", flush=True)
    # Apply enough independent cold paths to force eviction. These IDs
    # cannot collide with the few attempts made through the Rust adapter.
    for i in range(5):
        sample(host, 100000 + i, [65 + i] * 1024, 1)
    observed("removed")


def serve(device, held, release, stop):
    pending = None
    while not stop.is_set():
        try:
            batch = device.batch()
        except (AssertionError, OSError):
            if stop.is_set():
                return
            raise
        for row in batch.values():
            if row.rid == pending:
                held.set()
                assert release.wait(timeout=20)
            if row.tokens == list(b"hold this reply"):
                pending = row.rid
            device.complete(row)


def run(binary, worker, model):
    assert version("ai-dynamo") == "1.8.0"
    with TemporaryDirectory() as td, ExitStack() as stack:
        root = Path(td)
        if model is None:
            assets(root / "mock")
        with socket.socket() as reserve:
            reserve.bind((reactor.HOST, 0))
            port = reserve.getsockname()[1]
        held, release, done = Event(), Event(), Event()
        if model is None:
            listener = stack.enter_context(socket.socket())
            listener.bind((reactor.HOST, 0))
            listener.listen(1)
            listener.settimeout(10)
            device_port = listener.getsockname()[1]
        else:
            device_env = os.environ.copy()
            device_env.pop("PYTHONPATH", None)
            gpu = stack.enter_context(process(sys.executable, "-m", "serving.compute_worker",
                                              "--model", str(model), env=device_env))
            device_port = reactor.listen_port(gpu.stdout, b"DEVICE")
            reactor.TIMEOUT = 490
        engine = stack.enter_context(process(binary, "--serve", "0", str(device_port), "--kv-events"))
        if model is None:
            link = stack.enter_context(listener.accept()[0])
            device = reactor.Worker(link, stack.enter_context(link.makefile("rb")))
            thread = Thread(target=serve, args=(device, held, release, done), daemon=True)
            thread.start()
        host = reactor.listen_port(engine.stdout)
        reactor.TIMEOUT = 15
        env = dict(os.environ, DYN_FILE_KV=str(root / "discovery"), HF_HUB_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false", DYN_DISCOVERY_BACKEND="file")
        processes = [engine]

        def launch(name, *cmd, **settings):
            log = stack.enter_context((root / name).open("wb"))
            proc = subprocess.Popen(cmd, env={**env, **settings}, stdout=log, stderr=subprocess.STDOUT)
            stack.callback(stop, proc)
            processes.append(proc)

        def stop(proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise

        launch("frontend", sys.executable, "-m", "dynamo.frontend", "--namespace", "rattle",
               "--discovery-backend", "file", "--http-host", reactor.HOST,
               "--http-port", str(port), "--router-mode", "kv")
        launch("worker", worker, "--host-port", str(host), "--model-path", str(model or root / "mock"),
               "--served-model-name", model.name if model else "mock", "--discovery-backend", "file",
               DYN_SYSTEM_PORT="29501")
        try:
            check(port, host, 29501, processes, model, held, release)
        except BaseException:
            for name in ("worker", "frontend"):
                print(name, (root / name).read_text(errors="replace")[-4000:], file=sys.stderr)
            raise
        finally:
            if model is None:
                done.set()
                release.set()
                link.shutdown(socket.SHUT_RDWR)
                thread.join(timeout=5)
                assert not thread.is_alive()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--model", type=Path, help="Optional local Qwen3-0.6B on a CUDA host")
    args = parser.parse_args()
    run(args.binary.resolve(), args.worker.resolve(), args.model.resolve() if args.model else None)
