"""Loopback routing, scheduler revalidation and interrupted-stream integration tests."""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager, suppress
import json
import socket
import sys
from tempfile import TemporaryFile
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from multidict import CIMultiDict

from protocols.route.index import Choice, page_keys
from serving.http_server import MockTokenizer
from serving.router import MAX_REPORT_BYTES, Router
from tests.http_smoke import (
    COMPLETIONS, STREAM, get_json, post, read_event, read_remaining, wait_idle, wait_ready,
)


WIDTH = 4


async def check_router_limits():
    valid = dict(model="mock", page_size=WIDTH, epoch=1, seq=0, queue=0, gpu=[], cpu=[])
    snapshot = json.dumps(valid).encode()
    started, cancelled = asyncio.Event(), asyncio.Event()
    received = []

    async def report(request):
        assert "full" in request.query
        return web.Response(body=body, content_type="application/json")

    async def hold(request):
        received.append((await request.json())["request_id"])
        started.set()
        await cancelled.wait()
        return web.json_response({"id": received[-1]})

    async def cancel(request):
        assert request.match_info["request_id"] == received[0]
        cancelled.set()
        return web.json_response({"cancelled": True})

    def completion(rid):
        return SimpleNamespace(headers=CIMultiDict(), json=AsyncMock(return_value={"prompt": "x", "request_id": rid}))

    worker = web.Application()
    worker.router.add_get("/routing", report)
    worker.router.add_post(COMPLETIONS, hold)
    worker.router.add_delete(COMPLETIONS + "/{request_id}", cancel)
    async with (
        asyncio.timeout(5), TestServer(worker) as server,
        aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=1)) as client,
        aiohttp.ClientSession() as control,
    ):
        args = SimpleNamespace(workers=[server.port], page_size=WIDTH, served_model_name="mock")
        index = Mock()
        index.snapshot.return_value = "applied"
        index.choose.return_value = Choice(0, 1, 0, 0, 0, 0, True)
        router = Router(args, index, client, control, MockTokenizer())
        body = snapshot
        await router.sync(True)
        for body in (
            b"[" * 10000 + b"]" * 10000, snapshot + b" " * MAX_REPORT_BYTES,
            json.dumps(dict(valid, gpu={})).encode(), json.dumps(dict(valid, cpu="")).encode(),
        ):
            assert router.replicas[0].online
            await router.sync(True)
            assert not router.replicas[0].online
            body = snapshot
            await router.sync(False)
        assert router.replicas[0].online

        # Saturate the generation pool. A rejected request must never dispatch later.
        async with asyncio.TaskGroup() as tasks:
            first = tasks.create_task(router.complete(completion("first")))
            await started.wait()
            assert (await router.complete(completion("busy"))).status == 429
            cancel = SimpleNamespace(headers=CIMultiDict(), match_info={"request_id": "first"})
            assert (await router.cancel(cancel)).status == 200
        assert first.result().status == 200 and not router.active
        assert (await router.complete(completion("busy"))).status == 200
        assert len(received) == 2 and received[0] != received[1]


@asynccontextmanager
async def server(role, port, *args, width=WIDTH, timeout=10, ready=wait_ready):
    with TemporaryFile() as log:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "serving.router", role, "--port", str(port),
            "--page-size", str(width), *map(str, args), stdout=log, stderr=log,
        )
        try:
            async with aiohttp.ClientSession(
                base_url=f"http://127.0.0.1:{port}", timeout=aiohttp.ClientTimeout(total=timeout),
            ) as session:
                await asyncio.wait_for(ready(session, process), timeout + 1)
                yield session
        except Exception:
            log.seek(0)
            print(log.read().decode(errors="replace"), file=sys.stderr)
            raise
        finally:
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=min(30, timeout))
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
        if process.returncode:
            log.seek(0)
            raise AssertionError(f"{role} exit {process.returncode}: {log.read()!r}")


async def routed(front, prompt, worker, pages, epoch=1):
    async with front.post(COMPLETIONS, json={"prompt": prompt, "max_tokens": 1}) as response:
        assert response.status == 200, await response.text()
        headers = response.headers
        assert int(headers["X-Replica"]) == worker, headers
        assert int(headers["X-Hint-GPU-Pages"]) == pages, headers
        assert int(headers["X-Hint-Epoch"]) == epoch, headers
        body = await response.json()
        assert body["id"] == headers["X-Request-ID"]
        return body["choices"]


async def sync(front, full=False):
    return await get_json(front, "POST", "/routing?full" if full else "/routing")


async def check_hints(workers, a, b):
    prompt = "abcdefgh!"
    sticky = page_keys(list(prompt.encode()), WIDTH)[0] % 2
    owner = 1 - sticky
    warm = workers[owner]
    expected = (await post(warm, prompt=prompt, max_tokens=1))["choices"]
    assert (await sync(a))[owner]["events"] == 1
    assert (await sync(a))[owner]["events"] == 1  # duplicate
    assert await routed(a, list(prompt.encode()), owner, 2) == expected
    assert (await wait_idle(warm))["driver"]["hits"] == 8
    # Same request, independent cold index on B. A routes using an outdated hit after flush.
    assert await routed(b, prompt, sticky, 0) == expected
    await get_json(warm, "POST", "/flush_cache")
    assert await routed(a, prompt, owner, 2) == expected
    assert (await wait_idle(warm))["driver"]["hits"] == 0

    await get_json(warm, "POST", "/flush_cache")
    await sync(a)
    await post(warm, prompt="xyz12345?", max_tokens=1)
    await sync(a)
    # B skipped multiple publications. It must notice the gap and repair by snapshot.
    state = (await sync(b))[owner]
    assert state["gaps"] == 1 and state["snapshots"] == 2, state
    assert await routed(a, prompt, sticky, 2) == expected
    assert await routed(b, prompt, sticky, 2) == expected
    assert await routed(a, "xyz12345?", owner, 2) == await routed(b, "xyz12345?", owner, 2)
    # Lost last eviction, with no subsequent writes. A full reconciliation clears it.
    for worker in workers:
        await get_json(worker, "POST", "/flush_cache")
    await sync(a, True)
    await sync(b, True)
    assert await routed(b, prompt, sticky, 0) == expected


async def check_stream(workers, a, b):
    payload = {"prompt": "B", "max_tokens": 64, "request_id": "shared", **STREAM}
    attempt = {"X-Rattle-Attempt": "current"}
    async with a.post(COMPLETIONS, json=payload, headers=attempt) as stream:
        assert stream.headers["X-Replica"] == "0"
        first = await read_event(stream)
        assert first["id"] == "shared" and first["choices"][0]["text"]
        await get_json(a, "POST", COMPLETIONS, status=409, json=payload)
        await get_json(b, "DELETE", COMPLETIONS + "/shared", status=404)
        # Same external ID on B, same worker, distinct cancellation scope.
        async with b.post(COMPLETIONS, json=payload) as peer:
            assert peer.status == 200, await peer.text()
            assert peer.headers["X-Replica"] == "0"
            await sync(a)
            await routed(a, "B", 1, 0)
            await get_json(a, "DELETE", COMPLETIONS + "/shared", status=404)
            await get_json(a, "DELETE", COMPLETIONS + "/shared", status=404,
                           headers={"X-Rattle-Attempt": "obsolete"})
            assert await get_json(a, "DELETE", COMPLETIONS + "/shared", headers=attempt) == {
                "id": "shared", "cancelled": True,
            }
            tail = await read_remaining(stream)
            assert tail[-2]["choices"][0]["finish_reason"] == "cancelled", tail
            assert 1 <= tail[-1]["usage"]["completion_tokens"] < 64
            assert (await read_event(peer))["choices"][0]["text"]
            peer.close()
    assert (await wait_idle(workers[0]))["cancelled_requests"] == 2
    await sync(a)
    await get_json(a, "DELETE", COMPLETIONS + "/shared", status=404)
    await get_json(a, "POST", COMPLETIONS, status=400, json={"prompt": [128]})
    await get_json(a, "POST", COMPLETIONS, status=400, json={"prompt": "x", "temperature": 1})
    await routed(a, "B", 0, 0)
    async with a.post(COMPLETIONS, json={"prompt": "C", "max_tokens": 3, **STREAM}) as r:
        events = await read_remaining(r)
        assert len(events) == 4 and all(e["id"] == r.headers["X-Request-ID"] for e in events)
        assert events[-2]["choices"][0]["finish_reason"] == "length"
        assert events[-1]["usage"]["completion_tokens"] == 3


async def interrupted_stream(front, worker, port):
    # Replacement test double advertises a synthetic CPU tier and truncates its reply.
    calls = []
    prompt = next(f"{i:04}!" for i in range(100)
                  if page_keys(list(f"{i:04}".encode()), WIDTH)[0] % 2 == 0)

    version = (2, 5)

    async def snapshot(request):
        pages = ({"gpu": [], "cpu": page_keys(list(prompt.encode()), WIDTH)}
                 if "full" in request.query else {"put_gpu": [], "put_cpu": [], "remove": []})
        return web.json_response({
            "model": "mock", "page_size": WIDTH, "epoch": version[0], "seq": version[1],
            "queue": 0, **pages,
        })

    async def truncate(request):
        calls.append(await request.json())
        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await stream.prepare(request)
        await stream.write(b'data: {"id":"internal","choices":[{"text":"a"}]}\n\n')
        return stream

    app = web.Application()
    app.router.add_get("/routing", snapshot)
    app.router.add_post(COMPLETIONS, truncate)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", port).start()
        await sync(front, True)
        assert (await sync(front))[1]["online"]  # Exact duplicate.
        for version in ((2, 4), (1, 99)):
            assert not (await sync(front))[1]["online"], version
            await routed(front, prompt, 0, 0)
            await get_json(worker, "POST", "/flush_cache")
            assert not (await sync(front, True))[1]["online"]
            version = (2, 5)
            assert (await sync(front, True))[1]["online"]
        version = (3, 0)
        assert (await sync(front))[1]["online"]
        before = (await wait_idle(worker))["submitted_requests"]
        async with front.post(COMPLETIONS, json={"prompt": prompt, **STREAM}) as r:
            assert r.headers["X-Replica"] == "1" and r.headers["X-Hint-Epoch"] == "3"
            assert r.headers["X-Hint-CPU-Pages"] == "1"
            first = await read_event(r)
            assert first["id"] == r.headers["X-Request-ID"] and first["choices"][0]["text"] == "a"
            assert (await read_event(r))["error"]["type"] == "server_error"
            assert await read_event(r) is None and await r.read() == b""
        assert len(calls) == 1 and calls[0]["prompt"] == prompt
        assert (await wait_idle(worker))["submitted_requests"] == before
    finally:
        await runner.cleanup()


async def reserve_ports():
    async with AsyncExitStack() as reservations:
        sockets = [reservations.enter_context(socket.socket()) for _ in range(4)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]


async def run(scheduler, index):
    await check_router_limits()
    x, y, p, q = await reserve_ports()
    worker = ["--binary", scheduler, "--num-pages", 16, "--mock-delay-ms", 25, "--epoch", 1]
    frontend = ["--index", index, "--workers", x, y, "--poll-ms", 0]
    async with AsyncExitStack() as stack:
        w0 = await stack.enter_async_context(server("worker", x, *worker))
        async with server("worker", y, *worker) as w1:
            a = await stack.enter_async_context(server("frontend", p, *frontend))
            async with server("frontend", q, *frontend) as b:
                assert all(r["online"] for r in await sync(a))
                await check_hints((w0, w1), a, b)
                await check_stream((w0, w1), a, b)
        assert not (await sync(a))[1]["online"]
        await routed(a, "C", 0, 0)
        # Restart B with periodic polling. No manual sync after the new publication.
        async with server("frontend", q, "--index", index, "--workers", x, y, "--poll-ms", 25) as b:
            payload = {"prompt": "poll!", "max_tokens": 1}
            expected = await post(w0, **payload)
            async with asyncio.timeout(3):
                while True:
                    async with b.post(COMPLETIONS, json=payload) as response:
                        assert (await response.json())["choices"] == expected["choices"]
                        if response.headers["X-Hint-GPU-Pages"] == "1":
                            break
                    await asyncio.sleep(0.03)
        await interrupted_stream(a, w0, y)


if __name__ == "__main__":
    asyncio.run(run(*sys.argv[1:]))
    print("Two-worker, two-frontend routing and interrupted-stream tests passed")
