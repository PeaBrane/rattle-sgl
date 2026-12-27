"""Exercise Rattle's event stream against the released Dynamo standalone indexer."""

import argparse
import asyncio
from contextlib import ExitStack, asynccontextmanager, suppress
from importlib.metadata import version
import signal
import socket
import sys
from tempfile import TemporaryFile

import aiohttp
import msgpack
import zmq.asyncio

from serving.kv_events import SNAPSHOT_SECONDS, install
from tests.http_smoke import COMPLETIONS, get_json, post, read_event, read_remaining, wait_idle


WIDTH = 4
PROMPT = "abcdefgh!"
FORK = "abcdwxyz!"


@asynccontextmanager
async def server(module, port, *args):
    with TemporaryFile() as log:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", module, "--port", str(port), *map(str, args),
            stdout=log, stderr=log,
        )
        try:
            async with aiohttp.ClientSession(
                base_url=f"http://127.0.0.1:{port}", timeout=aiohttp.ClientTimeout(total=5),
            ) as session:
                async with asyncio.timeout(20):
                    while True:
                        assert proc.returncode is None, (module, proc.returncode)
                        try:
                            async with session.get("/health") as response:
                                if response.status == 200:
                                    break
                        except aiohttp.ClientConnectorError:
                            pass
                        await asyncio.sleep(0.05)
                yield session
                assert proc.returncode is None, (module, proc.returncode)
        except Exception:
            log.seek(0)
            print(log.read().decode(errors="replace")[-4096:], file=sys.stderr)
            raise
        finally:
            with suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), 5)
            except TimeoutError:
                proc.kill()
                await proc.wait()
        allowed = (0, -signal.SIGTERM) if module == "dynamo.indexer" else (0,)
        assert proc.returncode in allowed, (module, proc.returncode)


@asynccontextmanager
async def registered(indexer, worker_id, endpoint):
    identity = {"model_name": "mock", "instance_id": worker_id, "dp_rank": 0,
                "routing_group": "default"}
    async with indexer.post("/register", json={
        **identity, "block_size": WIDTH, "endpoint": endpoint, "idempotent_stores": True,
    }) as response:
        assert response.status == 201, await response.text()
    try:
        yield
    finally:
        async with indexer.post("/unregister", json=identity) as response:
            assert 200 <= response.status < 300, await response.text()


async def score(indexer, worker_id, prompt):
    tokens = list(prompt.encode("ascii")) if isinstance(prompt, str) else prompt
    body = await get_json(indexer, "POST", "/query", json={
        "model_name": "mock", "token_ids": tokens,
    })
    worker = str(worker_id)
    gpu = body["scores"].get(worker, {}).get("0", 0)
    if gpu:
        summary = body["instances"][worker]
        assert summary["gpu"] == summary["longest_matched"] == gpu, body
    return gpu


async def expect(indexer, worker_id, prompt, tokens):
    deadline = asyncio.get_running_loop().time() + 4
    while (actual := await score(indexer, worker_id, prompt)) != tokens:
        assert asyncio.get_running_loop().time() < deadline, (prompt, actual, tokens)
        await asyncio.sleep(0.03)


async def cancel_queued(worker):
    # The first request reserves all pages, so the other prompt cannot have run.
    async with worker.post(COMPLETIONS, json={
        "prompt": "q", "max_tokens": 32, "request_id": "active", "stream": True,
    }) as active:
        assert active.status == 200 and await read_event(active)
        async with worker.post(COMPLETIONS, json={
            "prompt": PROMPT, "max_tokens": 1, "request_id": "queued", "stream": True,
        }) as queued:
            assert queued.status == 200
            assert (await get_json(worker, "GET", "/metrics"))["driver"]["waiting"] == 1
            await get_json(worker, "DELETE", f"{COMPLETIONS}/queued")
            events = await read_remaining(queued)
            assert events[-1]["choices"][0]["finish_reason"] == "cancelled"
        await get_json(worker, "DELETE", f"{COMPLETIONS}/active")
        await read_remaining(active)
    await wait_idle(worker)


async def lost_flush(worker, indexer, source, relay):
    # Forward original frames unchanged, except for one deliberately lost clear.
    with zmq.asyncio.Context() as context, context.socket(zmq.SUB) as sub, \
            context.socket(zmq.XPUB) as pub:
        sub.linger = pub.linger = 0
        pub.bind(relay)
        async with registered(indexer, 2, relay), asyncio.timeout(3 * SNAPSHOT_SECONDS):
            assert await pub.recv() == b"\x01"
            sub.subscribe(b"")
            sub.connect(source)
            initial = await sub.recv_multipart()
            assert initial[0] == b"" and len(initial[1]) == 8
            _, events, rank = msgpack.unpackb(initial[2], raw=False)
            assert rank == 0 and events[0]["type"] == "AllBlocksCleared"
            await pub.send_multipart(initial)
            await expect(indexer, 2, PROMPT, 8)
            await get_json(worker, "POST", "/flush_cache")
            lost = await sub.recv_multipart()
            assert msgpack.unpackb(lost[2], raw=False)[1] == [{"type": "AllBlocksCleared"}]
            assert await score(indexer, 2, PROMPT) == 8
            repaired = await sub.recv_multipart()
            assert int.from_bytes(repaired[1], "big") == int.from_bytes(initial[1], "big") + 2
            await pub.send_multipart(repaired)
            await expect(indexer, 2, PROMPT, 0)


async def run(binary):
    assert version("ai-dynamo-runtime") == "1.8.0"
    for bad in ("tcp://0.0.0.0:8000", "tcp://127.0.0.1:65536", "ipc:///tmp/events"):
        try:
            install(None, bad, WIDTH, 8)
        except ValueError:
            continue
        raise AssertionError(f"accepted unsafe endpoint {bad}")
    with ExitStack() as reservations:
        sockets = [reservations.enter_context(socket.socket()) for _ in range(4)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        http, zmq_port, relay_port, api = [sock.getsockname()[1] for sock in sockets]
    source = f"tcp://127.0.0.1:{zmq_port}"
    relay = f"tcp://127.0.0.1:{relay_port}"
    args = ("serving.http_server", http, "--binary", binary, "--model", "mock",
            "--num-pages", 8, "--page-size", WIDTH, "--chunk-size", WIDTH,
            "--mock-delay-ms", 40, "--kv-events", source)
    async with server("dynamo.indexer", api, "--threads", 1) as indexer:
        async with server(*args) as worker:
            cold = await post(worker, prompt=PROMPT, max_tokens=1)
            async with registered(indexer, 1, source):
                await expect(indexer, 1, PROMPT, 8)
                await expect(indexer, 1, FORK, 4)
                warm = await post(worker, prompt=PROMPT, max_tokens=1)
                assert warm["choices"] == cold["choices"]
                assert (await wait_idle(worker))["driver"]["hits"] == 8
                await post(worker, prompt=FORK, max_tokens=1)
                await expect(indexer, 1, FORK, 8)
                await expect(indexer, 1, PROMPT, 8)
                # An exact pool-sized prompt forces every older edge out.
                full = list(range(32))
                await post(worker, prompt=full, max_tokens=1)
                await expect(indexer, 1, full, 32)
                await expect(indexer, 1, PROMPT, 0)
                await get_json(worker, "POST", "/flush_cache")
                await expect(indexer, 1, full, 0)
                await post(worker, prompt=PROMPT, max_tokens=1)
                await expect(indexer, 1, PROMPT, 8)
            await lost_flush(worker, indexer, source, relay)
            await post(worker, prompt=PROMPT, max_tokens=1)
            assert (await wait_idle(worker))["driver"]["hits"] == 0
            async with registered(indexer, 3, source):
                await expect(indexer, 3, PROMPT, 8)
        # A fresh registration avoids inheriting the old sequence watermark.
        async with server(*args) as worker, registered(indexer, 4, source):
            await cancel_queued(worker)
            await post(worker, prompt=FORK, max_tokens=1)
            await expect(indexer, 4, FORK, 8)
            # The cancelled PROMPT can match the shared page, never its unwritten suffix.
            await expect(indexer, 4, PROMPT, 4)
            assert await score(indexer, 3, PROMPT) == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    asyncio.run(run(parser.parse_args().binary))
    print("Dynamo 1.8.0 KV overlap, eviction, lost flush, reconnect and restart passed")
