"""Exercise the real scheduler and mock HTTP model over TCP."""

import argparse
import asyncio
from contextlib import suppress
import json
import socket
import sys
from tempfile import TemporaryFile
from types import SimpleNamespace

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from serving.driver import Event
from serving.http_server import Completion, json_completion, stream_completion


COMPLETIONS = "/v1/completions"
STREAM = {"stream": True, "stream_options": {"include_usage": True}}


async def get_json(session, method, endpoint, status=200, **kwargs):
    async with session.request(method, endpoint, **kwargs) as response:
        assert response.status == status, (method, endpoint, response.status, await response.text())
        return await response.json()


async def post(session, **payload):
    return await get_json(session, "POST", COMPLETIONS, json=payload)


async def read_event(response):
    line = await response.content.readline()
    assert line.startswith(b"data: "), line
    assert await response.content.readline() == b"\n"
    data = line[6:].strip()
    return None if data == b"[DONE]" else json.loads(data)


async def read_remaining(response):
    events = []
    while (event := await read_event(response)) is not None:
        assert "error" not in event, event
        events.append(event)
    assert await response.read() == b""
    return events


async def wait_idle(session):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5
    while True:
        stats = await get_json(session, "GET", "/metrics")
        driver = stats["driver"]
        if not (stats["active_requests"] or driver["active"] or driver["waiting"]):
            assert driver["pinned"] == 0, stats
            return stats
        assert loop.time() < deadline, stats
        await asyncio.sleep(0.01)


async def check_split_character():
    class SplitTokenizer:
        def decode(self, tokens, **kwargs):
            return b"".join([b"A\xe2", b"\x82\xac"][i] for i in tokens).decode(errors="replace")

    async def stream(request):
        completion = Completion("split", 1, 1)
        completion.events.put_nowait(Event(1, 0, False, ""))
        if "stop" in request.query:
            completion.events.put_nowait(Event(1, None, True, "cancelled"))
        else:
            completion.events.put_nowait(Event(1, 1, True, "length"))
        service = SimpleNamespace(tokenizer=SplitTokenizer())
        if "json" in request.query:
            return await json_completion(service, completion, {})
        return await stream_completion(request, service, completion, {}, True)

    app = web.Application()
    app.router.add_get("/", stream)
    async with TestClient(TestServer(app)) as client:
        for url, reason, last, count in (("/", "length", "€", 2), ("/?stop", "cancelled", "", 1)):
            async with client.get(url) as response:
                first, end, usage = await read_remaining(response)
                assert first["choices"][0]["text"] == "A"
                assert end["choices"][0]["text"] == last, end
                assert end["choices"][0]["finish_reason"] == reason
                assert usage["usage"]["completion_tokens"] == count
        async with client.get("/?stop&json") as response:
            result = await response.json()
            assert result["choices"][0]["text"] == ""
            assert result["choices"][0]["finish_reason"] == "cancelled"
            assert result["usage"]["completion_tokens"] == 1


async def check_stream(session):
    prompt = "the same text each time"
    plain = await post(session, prompt=list(prompt.encode("ascii")), max_tokens=5)
    assert plain["usage"] == {
        "prompt_tokens": len(prompt), "completion_tokens": 5, "total_tokens": len(prompt) + 5,
    }
    assert plain["choices"][0]["finish_reason"] == "length", plain
    async with session.post(COMPLETIONS, json={
        "prompt": prompt, "max_tokens": 5, "temperature": 0, "ignore_eos": True, **STREAM,
    }) as response:
        assert response.status == 200, await response.text()
        assert response.content_type == "text/event-stream"
        events = await read_remaining(response)
        assert all(event["id"] == response.headers["X-Request-ID"] for event in events), events
    choices = [event["choices"][0] for event in events[:-1]]
    assert len(choices) == 5, choices
    assert all(choice["finish_reason"] is None for choice in choices[:-1]), choices
    assert choices[-1]["finish_reason"] == "length", choices
    assert "".join(choice["text"] for choice in choices) == plain["choices"][0]["text"], events
    assert events[-1]["choices"] == [] and events[-1]["usage"] == plain["usage"], events


async def check_cancellation(session):
    async with session.post(COMPLETIONS, json={
        "prompt": "a", "max_tokens": 64, "request_id": "running", **STREAM,
    }) as running:
        assert running.status == 200, await running.text()
        first = await read_event(running)
        assert first["choices"][0]["text"], first
        stats = await get_json(session, "GET", "/metrics")
        assert stats["forward_in_progress"], stats
        assert await get_json(session, "GET", "/health") == {"status": "ok"}
        await get_json(session, "POST", "/flush_cache", status=409)
        await get_json(session, "POST", COMPLETIONS, status=409, json={
            "prompt": "another", "request_id": "running",
        })
        # The running request reserves the whole pool, leaving its peer queued.
        async with session.post(COMPLETIONS, json={
            "prompt": "b", "max_tokens": 8, "request_id": "queued", **STREAM,
        }) as queued:
            assert queued.status == 200, await queued.text()
            assert await get_json(session, "DELETE", f"{COMPLETIONS}/queued") == {
                "id": "queued", "cancelled": True,
            }
            events = await read_remaining(queued)
            assert events[0]["choices"][0]["finish_reason"] == "cancelled", events
            assert events[-1]["usage"]["completion_tokens"] == 0, events

        assert await get_json(session, "DELETE", f"{COMPLETIONS}/running") == {
            "id": "running", "cancelled": True,
        }
        events = await read_remaining(running)
        assert events[-2]["choices"][0]["finish_reason"] == "cancelled", events
        assert 1 <= events[-1]["usage"]["completion_tokens"] < 64, events
    await get_json(session, "DELETE", f"{COMPLETIONS}/running", status=404)
    stats = await wait_idle(session)
    assert stats["cancelled_requests"] == 2, stats

    async with session.post(COMPLETIONS, json={
        "prompt": "c", "max_tokens": 64, "request_id": "disconnect", **STREAM,
    }) as disconnected:
        assert disconnected.status == 200, await disconnected.text()
        assert (await read_event(disconnected))["choices"][0]["text"]
        disconnected.close()
    stats = await wait_idle(session)
    assert stats["cancelled_requests"] == 3, stats


async def check_reuse(session):
    results = await asyncio.gather(*(
        post(session, prompt=f"prompt {num}", max_tokens=4) for num in range(4)
    ))
    assert len({result["id"] for result in results}) == 4, results
    assert all(result["usage"]["completion_tokens"] == 4 for result in results), results
    stats = await wait_idle(session)
    assert stats["max_batch_rows"] >= 2, stats
    assert await get_json(session, "POST", "/flush_cache") == {"flushed": True}
    empty = (await wait_idle(session))["driver"]
    assert empty["cached"] == 0 and empty["free"] == 8, empty

    prompt = "abcdefgh" * 8
    warm = await post(session, prompt=prompt, max_tokens=1)
    replay = await post(session, prompt=prompt, max_tokens=1)
    assert replay["choices"] == warm["choices"], (replay, warm)
    assert (await wait_idle(session))["driver"]["hits"] > empty["hits"]
    replacement = await post(session, prompt="ABCDEFGH" * 8, max_tokens=1)
    assert replacement["usage"]["completion_tokens"] == 1, replacement
    assert await get_json(session, "POST", "/flush_cache") == {"flushed": True}
    final = (await wait_idle(session))["driver"]
    assert final["cached"] == 0 and final["free"] == 8, final


async def wait_ready(session, process):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10
    while True:
        try:
            await get_json(session, "GET", "/health")
            return
        except aiohttp.ClientConnectorError:
            assert process.returncode is None, f"server exited with code {process.returncode}"
            assert loop.time() < deadline, "server did not become ready"
            await asyncio.sleep(0.05)


async def smoke(binary):
    await check_split_character()
    with socket.socket() as port_reservation:
        port_reservation.bind(("127.0.0.1", 0))
        port = port_reservation.getsockname()[1]

    with TemporaryFile() as log:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "serving.http_server", "--binary", binary, "--model", "mock",
            "--port", str(port), "--num-pages", "8", "--page-size", "8", "--batch-size", "4",
            "--chunk-size", "4", "--mock-delay-ms", "50", stdout=log, stderr=log,
        )
        try:
            async with aiohttp.ClientSession(
                base_url=f"http://127.0.0.1:{port}", timeout=aiohttp.ClientTimeout(total=10),
            ) as session:
                await wait_ready(session, process)
                invalid = ({"prompt": []}, {"prompt": [128]}, {"prompt": "a", "max_tokens": 65})
                for payload in invalid:
                    await get_json(session, "POST", COMPLETIONS, status=400, json=payload)
                await check_stream(session)
                await check_cancellation(session)
                await check_reuse(session)
        except Exception:
            log.seek(0)
            print(log.read().decode(errors="replace"), file=sys.stderr, end="")
            raise
        finally:
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=5)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
        if process.returncode != 0:
            log.seek(0)
            raise AssertionError(f"server shutdown exited with {process.returncode}\n"
                                 + log.read().decode(errors="replace"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    args = parser.parse_args()
    asyncio.run(smoke(args.binary))
    print("HTTP smoke passed")


if __name__ == "__main__":
    main()
