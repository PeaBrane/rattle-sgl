"""Exercise the released Dynamo frontend, a sidecar and the checked Rattle driver."""

import argparse
import asyncio
from contextlib import ExitStack, suppress
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import aiohttp
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers


COMPLETIONS = "/v1/completions"
CHAT = "/v1/chat/completions"
STREAM = {"stream": True, "stream_options": {"include_usage": True}}
PROMPT = "The capital of Italy is Rome. The capital of Japan is Tokyo. The capital of France is"


def fixture(folder):
    folder.mkdir()
    vocab = {chr(i): i for i in range(128)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="?"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    tokenizer.decoder = decoders.Fuse()
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "vocab_size": 128,
        "bos_token_id": 2, "eos_token_id": 3, "max_position_embeddings": 4096,
        "num_hidden_layers": 1, "num_attention_heads": 1, "hidden_size": 64,
    }))
    (folder / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "\x02", "eos_token": "\x03",
        "chat_template": "{% for m in messages %}{{ m.role }}={{ m.content }}|{% endfor %}assistant=",
    }))
    return folder


def ports():
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(4)]
        # Dynamo 1.8 parses DYN_SYSTEM_PORT as a signed 16-bit value.
        for port in range(29500, 32768):
            try:
                sockets[2].bind(("127.0.0.1", port))
                break
            except OSError:
                continue
        else:
            raise RuntimeError("no available system port")
        for sock in (sockets[0], sockets[1], sockets[3]):
            sock.bind(("127.0.0.1", 0))
        return [str(sock.getsockname()[1]) for sock in sockets]


async def stop(process):
    if process.returncode is not None:
        return
    with suppress(ProcessLookupError):
        process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=10)
    except TimeoutError:
        with suppress(ProcessLookupError):
            process.kill()
        await process.wait()
        raise AssertionError(f"process {process.pid} failed to stop")


async def wait_ready(client, url, processes, check=None, *, timeout=90):
    async with asyncio.timeout(timeout):
        while True:
            for name, process in processes.items():
                if process.returncode is not None:
                    raise AssertionError(f"{name} exited with {process.returncode} before {url}")
            try:
                async with client.get(url, timeout=3) as response:
                    if response.status == 200 and (check is None or check(await response.json())):
                        return
            except (aiohttp.ClientConnectionError, TimeoutError):
                pass
            await asyncio.sleep(0.2)


async def send(client, url, **payload):
    async with client.post(url, json=payload) as response:
        assert response.status == 200, (url, response.status, await response.text())
        return await response.json()


async def idle(client, worker):
    async with asyncio.timeout(10):
        while True:
            async with client.get(worker + "/metrics") as response:
                response.raise_for_status()
                stats = await response.json()
            driver = stats["driver"]
            if not stats["forward_in_progress"] and not stats["active_requests"] and not (
                driver["active"] or driver["waiting"]
            ):
                assert driver["pinned"] == driver["committed"] == 0, stats
                return stats
            await asyncio.sleep(0.02)


async def events(response):
    assert response.status == 200 and response.content_type == "text/event-stream", (
        response.status, await response.text(),
    )
    async for line in response.content:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        event = json.loads(data)
        assert "error" not in event, event
        yield event
    raise AssertionError("missing SSE terminator")


async def compare_stream(client, url, payload, plain):
    async with client.post(url, json={**payload, **STREAM}) as response:
        chunks = [event async for event in events(response)]
    choices = [choice for chunk in chunks for choice in chunk["choices"]]
    end = [choice["finish_reason"] for choice in choices if choice.get("finish_reason")]
    expected = plain["choices"][0]
    assert end == [expected["finish_reason"]], chunks
    if url.endswith(CHAT):
        text = "".join(choice["delta"].get("content") or "" for choice in choices)
        assert text == expected["message"]["content"], (chunks, plain)
    else:
        text = "".join(choice["text"] for choice in choices)
        assert text == expected["text"], (chunks, plain)
    usage = [chunk["usage"] for chunk in chunks if chunk.get("usage")]
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        assert usage and usage[-1][key] == plain["usage"][key], chunks
    return text


async def snapshots(client, sidecar, kv):
    # Dynamo publishes the gauges asynchronously. A worker-local prefix hit
    # alone cannot demonstrate that the external subscriber saw a store.
    async with asyncio.timeout(10):
        while True:
            async with client.get(sidecar + "/metrics") as response:
                response.raise_for_status()
                lines = (await response.text()).splitlines()
            blocks = [float(line.split()[-1]) for line in lines
                      if line.startswith("dynamo_component_total_blocks")]
            stores = sum(float(line.split()[-1]) for line in lines if (
                line.startswith("dynamo_component_kv_publisher_zmq_events_total")
                and 'stage="accepted"' in line and 'event_type="stored"' in line
            ))
            if 256 in blocks and (not kv or stores > 0):
                return {"total_blocks": 256, "accepted_stores": stores}
            await asyncio.sleep(0.2)


def same_completion(actual, expected):
    assert actual["choices"] == expected["choices"], actual
    # A cold restore may legitimately report a different cached-token count.
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        assert actual["usage"][key] == expected["usage"][key], actual


async def check_restore(client, frontend, worker, payload, expected):
    warm = await idle(client, worker)
    stats = warm["execution"]["stats"]
    assert stats["spills"] > 0 and warm["driver"]["cached"] > 0, warm
    assert await send(client, worker + "/internal/drop_gpu") == {"dropped": True}
    dropped = await idle(client, worker)
    cpu_cached = dropped["execution"]["stats"]["cpu_cached"]
    assert dropped["driver"]["cached"] == 0 and cpu_cached == stats["cpu_cached"] > 0, dropped

    restored = await send(client, frontend + COMPLETIONS, **payload)
    same_completion(restored, expected)
    after = await idle(client, worker)
    counters = after["execution"]["stats"]
    copies = counters["restores"] - dropped["execution"]["stats"]["restores"]
    assert copies > 0 and counters["copy_failures"] == 0, after
    return after["execution"], {"gpu_cached_after_drop": dropped["driver"]["cached"],
                                "cpu_cached_after_drop": cpu_cached, "restored_pages": copies}


async def check(client, frontend, worker, sidecar, model, kv, mode):
    base = {"model": model, "temperature": 0, "max_tokens": 8}
    payload = dict(base, prompt=PROMPT)
    direct = await send(client, worker + COMPLETIONS, **payload)
    before = await idle(client, worker)
    plain = await send(client, frontend + COMPLETIONS, **payload)
    actual = await compare_stream(client, frontend + COMPLETIONS, payload, plain)
    assert actual and actual == direct["choices"][0]["text"], (direct, plain)
    assert plain["choices"][0]["finish_reason"] == direct["choices"][0]["finish_reason"]
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        assert direct["usage"][key] == plain["usage"][key], (direct, plain)
    after = await idle(client, worker)
    reused = after["driver"]["hits"] - before["driver"]["hits"]
    assert reused > 0, (before, after)
    report = {}
    if mode == "spec":
        previous = before["execution"]["stats"]
        counters = after["execution"]["stats"]
        work = {key: counters[key] - previous[key] for key in ("rounds", "proposed")}
        assert all(delta > 0 for delta in work.values()), (before, after)
        report["completion_speculation"] = work
    messages = [
        {"role": "user", "content": "One"}, {"role": "assistant", "content": "Two"},
        {"role": "user", "content": "Three"},
    ]
    chat = dict(base, messages=messages)
    reply = await send(client, frontend + CHAT, **chat)
    text = await compare_stream(client, frontend + CHAT, chat, reply)
    if model == "mock":
        rendered = "user=One|assistant=Two|user=Three|assistant="
        oracle = await send(client, worker + COMPLETIONS, **base, prompt=rendered)
        assert text == oracle["choices"][0]["text"] and reply["usage"]["prompt_tokens"] == len(rendered)
    else:
        assert actual.strip().startswith("Paris"), actual

    async with client.post(frontend + COMPLETIONS, json={**payload, "temperature": 0.8}) as response:
        assert response.status == 400, (response.status, await response.text())

    cancelled = (await idle(client, worker))["cancelled_requests"]
    long_request = {**payload, **STREAM, "max_tokens": 1024,
                    "prompt": " Monday Tuesday Wednesday Thursday Friday Saturday Sunday" * 12}
    async with client.post(frontend + COMPLETIONS, json=long_request) as stream:
        async for event in events(stream):
            if event["choices"] and event["choices"][0].get("text"):
                break
        else:
            raise AssertionError("no data before disconnect")
        peer_payload = {**payload, "max_tokens": 1}
        if mode == "batch":
            peer = await send(client, frontend + COMPLETIONS, **peer_payload)
            assert actual.startswith(peer["choices"][0]["text"])
        else:
            async with client.post(worker + COMPLETIONS, json=peer_payload) as response:
                assert response.status == 429, (response.status, await response.text())
                report["busy_status"] = response.status
        stream.close()
    drained = await idle(client, worker)
    assert drained["cancelled_requests"] == cancelled + 1, drained
    if mode == "batch":
        assert drained["max_batch_rows"] >= 2, drained
        report["max_batch_rows"] = drained["max_batch_rows"]
    recovered = await send(client, frontend + COMPLETIONS, **payload)
    assert recovered["choices"][0]["text"] == actual, recovered
    if mode != "batch":
        same_completion(recovered, plain)
        if mode == "hicache":
            execution, report["hicache_restore"] = await check_restore(client, frontend, worker, payload, plain)
        else:
            execution = (await idle(client, worker))["execution"]
        assert execution["mode"] == mode, execution
        report["execution"] = execution
    gauges = await snapshots(client, sidecar, kv)
    return {"completion": actual, "chat": text, "reused_tokens": reused,
            "cancelled": 1, **report, **gauges}


async def smoke(args, directory):
    worker_port, frontend_port, system_port, event_port = ports()
    worker, frontend, sidecar = (f"http://127.0.0.1:{p}" for p in (worker_port, frontend_port, system_port))
    path = args.model or fixture(directory / "ascii")
    model = "qwen3" if args.model else "mock"
    mode = args.execution
    kv_enabled = args.kv_events or mode != "batch"
    kv = ["--kv-events", f"tcp://127.0.0.1:{event_port}"] if kv_enabled else []
    execution = [] if mode == "batch" else [
        "--execution", mode, "--controller", args.controller, "--batch-size", "1",
    ]
    processes = {}
    env = dict(os.environ, DYN_FILE_KV=str(directory / "discovery"), HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false")

    async def launch(module, *argv, **settings):
        child_env = {**env, **settings}
        if module == "serving.http_server" and args.model:
            child_env.pop("PYTHONPATH", None)
        with (directory / module).open("wb") as log:
            processes[module] = await asyncio.create_subprocess_exec(
                sys.executable, "-m", module, *argv, env=child_env,
                stdout=log, stderr=asyncio.subprocess.STDOUT,
            )

    try:
        async with asyncio.timeout(570 if args.model else 180), aiohttp.ClientSession() as client:
            await launch("serving.http_server", "--binary", args.binary, "--model", args.model or "mock",
                         "--served-model-name", model, "--token-api", "--port", worker_port,
                         "--mock-delay-ms", "0" if args.model else "15", *kv, *execution)
            await wait_ready(client, worker + "/internal/info", processes, timeout=300 if args.model else 90)
            if args.model:
                # Finish FlashInfer compilation before starting the active health probe.
                await send(client, worker + COMPLETIONS, model=model, prompt="Warm up", max_tokens=2)
            await launch("dynamo.frontend", "--namespace", "rattle", "--discovery-backend", "file",
                         "--http-host", "127.0.0.1", "--http-port", frontend_port,
                         "--router-mode", "kv" if kv else "round-robin")
            await launch("serving.dynamo_sidecar", "--worker-url", worker, "--model-name", path,
                         "--served-model-name", model, *kv, DYN_SYSTEM_PORT=system_port,
                         DYN_HEALTH_CHECK_ENABLED="true", DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS='["generate"]')
            await wait_ready(client, sidecar + "/health", processes)
            await wait_ready(client, frontend + "/health", processes)
            await wait_ready(client, frontend + "/v1/models", processes,
                             lambda body: model in [item["id"] for item in body["data"]])
            result = await check(client, frontend, worker, sidecar, model, kv_enabled, mode)
            assert all(proc.returncode is None for proc in processes.values())
    except BaseException:
        for name in processes:
            print(name, (directory / name).read_text(errors="replace")[-5000:], file=sys.stderr)
        raise
    finally:
        await asyncio.gather(*(stop(process) for process in processes.values()))
    return dict(result, model=model, kv_events=kv_enabled, dynamo=version("ai-dynamo"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", type=Path, help="local Qwen3-0.6B directory on a CUDA host")
    parser.add_argument("--kv-events", action="store_true")
    parser.add_argument("--execution", choices=("batch", "pd", "hicache", "spec"), default="batch")
    parser.add_argument("--controller", help="checked executable required for pd, hicache and spec")
    args = parser.parse_args()
    if args.execution != "batch" and (args.model is None or not args.controller):
        parser.error("pd, hicache and spec require --model and --controller")
    if args.execution == "batch" and args.controller:
        parser.error("--controller requires pd, hicache or spec")
    with TemporaryDirectory() as temp:
        print(json.dumps(asyncio.run(smoke(args, Path(temp)))), flush=True)
