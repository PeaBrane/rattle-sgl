"""Loopback replicas and independent, cache-aware completion frontends."""

import argparse
import asyncio
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import uuid

import aiohttp
from aiohttp import web

from protocols.route.index import MAX_PAGES, MAX_WORKERS, Index, page_keys
from . import http_server as http


COMPLETIONS = "/v1/completions"
# One full set of u64 puts and one of removals, including JSON separators.
MAX_REPORT_BYTES = 3 * 1024 * 1024
LOG = logging.getLogger(__name__)


class Prefixes:
    """Track candidates separately from what the scheduler has acknowledged."""

    def __init__(self, page_size: int, num_pages: int):
        self.width = page_size
        self.limit = min(num_pages, MAX_PAGES)
        self.probes = OrderedDict()
        self.pages = 0

    def observe(self, tokens: list[int] | None) -> None:
        if tokens is None:
            self.probes.clear()
            self.pages = 0
            return
        count = min(len(tokens) // self.width, self.limit)
        if not count:
            return
        prefix = tuple(tokens[:count * self.width])
        if prefix in self.probes:
            self.probes.move_to_end(prefix)
            return
        self.probes[prefix] = page_keys(prefix, self.width)
        self.pages += count
        while self.pages > self.limit or len(self.probes) > 64:
            self.pages -= len(self.probes.popitem(last=False)[1])

    def probe(self):
        # Freeze candidates so a later observation cannot change a pending probe.
        candidates = tuple(self.probes.items())
        return lambda driver: self._resident(driver, candidates)

    def _resident(self, driver, candidates) -> dict[int, tuple[int | None, tuple[int, ...]]]:
        # The trailing token keeps the last page eligible.
        result = {}
        for prefix, keys in candidates:
            hit = driver.lookup([*prefix, 0])
            parent = None
            for i, key in enumerate(keys[:hit // self.width]):
                edge = (parent, prefix[i * self.width:(i + 1) * self.width])
                if result.setdefault(key, edge) != edge:
                    break  # Never attach a suffix to a conflicting fingerprint.
                parent = key
        return result


class Publisher:
    """Project bounded, recently observed prompts onto actual scheduler residency."""

    def __init__(self, args):
        self.args = args
        self.prefixes = Prefixes(args.page_size, args.num_pages)
        self.present = set()
        self.host = set()
        self.queue = 0
        self.seq = 0
        self.delta = {"put_gpu": [], "put_cpu": [], "remove": []}

    def sample_cache(self, cache):
        # Run on the serialized model thread after all DMA and scheduler work drains.
        width = self.args.page_size
        gpu = {
            page_keys(image.prefix, width)[-1] for image in cache.gpu.values()
            if cache.driver.lookup([*image.prefix, 0]) == len(image.prefix)
        }
        cpu = {page_keys(image.prefix, width)[-1] for image in cache.cpu.values()}
        return frozenset(gpu), frozenset(cpu - gpu)

    async def report(self, request):
        service = request.app[http.SERVICE]
        if service.failed:
            return http.error(503, "worker unavailable")
        if getattr(service, "mode", None) == "hicache":
            present, host = service.last_sample
            queue = int(service.forward_in_progress)
        else:
            present, host = set(await service.inspect_cache(self.prefixes.probe())), set()
            queue = len(service.active)
        if (present, host, queue) != (self.present, self.host, self.queue):
            self.seq += 1
            self.delta = {
                "put_gpu": sorted(present - self.present), "put_cpu": sorted(host - self.host),
                "remove": sorted((self.present | self.host) - present - host),
            }
            self.present, self.host, self.queue = present, host, queue
        hints = {"gpu": sorted(present), "cpu": sorted(host)} if "full" in request.query else self.delta
        return web.json_response({
            "model": service.model, "page_size": self.args.page_size,
            "epoch": self.args.epoch, "seq": self.seq, "queue": queue, **hints,
        })


def worker(args):
    app = http.application(args)
    publisher = Publisher(args)

    async def observe(application):
        service = application[http.SERVICE]
        if getattr(service, "mode", None) == "hicache":
            service.sample_cache = publisher.sample_cache
            yield
            return
        observers = service.observers
        observers.append(publisher.prefixes.observe)
        try:
            yield
        finally:
            if publisher.prefixes.observe in observers:
                observers.remove(publisher.prefixes.observe)

    app.cleanup_ctx.append(observe)
    app.router.add_get("/routing", publisher.report)
    return app


@dataclass
class Replica:
    url: str
    online: bool = False
    version: tuple[int, int] | None = None
    gaps: int = 0
    snapshots: int = 0
    events: int = 0


class Router:
    def __init__(self, args, index, client, control, tokenizer):
        self.args = args
        self.index = index
        self.client = client
        self.control = control
        self.tokenizer = tokenizer
        self.replicas = [Replica(f"http://127.0.0.1:{port}") for port in args.workers]
        self.lock = asyncio.Lock()
        self.active = {}

    async def refresh(self, i, full):
        replica = self.replicas[i]
        try:
            endpoint = "/routing?full" if full else "/routing"
            async with self.control.get(replica.url + endpoint, timeout=2, allow_redirects=False) as r:
                if r.status != 200:
                    raise ValueError(f"worker status {r.status}")
                if r.content_type != "application/json":
                    raise ValueError("invalid routing content type")
                body = bytearray()
                async for chunk in r.content.iter_chunked(65536):
                    if len(body) + len(chunk) > MAX_REPORT_BYTES:
                        raise ValueError("oversized routing update")
                    body.extend(chunk)
                hints = json.loads(body)
            if not isinstance(hints, dict):
                raise ValueError("invalid routing update")
            if (type(hints.get("page_size")) is not int or hints["page_size"] != self.args.page_size
                    or hints.get("model") != self.args.served_model_name):
                raise ValueError("incompatible worker")
            del hints["page_size"], hints["model"]
            fields = {"gpu", "cpu"} if full else {"put_gpu", "put_cpu", "remove"}
            if hints.keys() != fields | {"epoch", "seq", "queue"}:
                raise ValueError("incomplete routing update")
            if any(not isinstance(hints[name], list) for name in fields):
                raise ValueError("invalid routing page list")
            version = hints["epoch"], hints["seq"]
            if full:
                if self.index.snapshot(i, **hints) != "applied":
                    raise ValueError("obsolete snapshot")
                replica.snapshots += 1
            else:
                result = self.index.event(i, **hints)
                replica.events += result == "applied"
                if result == "gap":
                    replica.gaps += 1
                    return await self.refresh(i, True)
                # The index ignores both duplicates and regressions. Only an
                # exact duplicate still confirms this endpoint's watermark.
                if result == "ignored" and version != replica.version:
                    raise ValueError("obsolete routing event")
            replica.version = version
            replica.online = True
        except (aiohttp.ClientError, TimeoutError, ValueError, TypeError, KeyError, RecursionError) as exc:
            if replica.online:
                LOG.warning("replica %d offline: %s", i, exc)
            replica.online = False

    async def sync(self, full):
        async with self.lock:
            await asyncio.gather(*(self.refresh(i, full or not replica.online)
                                   for i, replica in enumerate(self.replicas)))

    async def poll(self):
        counter = 0
        while True:
            await asyncio.sleep(self.args.poll_ms / 1000)
            counter += 1
            await self.sync(counter % 20 == 0)

    async def update(self, request):
        await self.sync("full" in request.query)
        return web.json_response([vars(replica) for replica in self.replicas])

    async def health(self, request):
        if not any(replica.online for replica in self.replicas):
            return http.error(503, "no available replica")
        return web.json_response({"status": "ok"})

    async def complete(self, request):
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                return http.error(400, "request must be a JSON object")
            attempt = http.request_attempt(request)
            tokens = http.prompt_tokens(payload, self.tokenizer)
        except web.HTTPRequestEntityTooLarge:
            return http.error(413, "request body exceeds 1 MiB")
        except (LookupError, ValueError, RecursionError):
            return http.error(400, "invalid JSON or prompt")
        rid = payload.get("request_id", f"cmpl-{uuid.uuid4().hex}")
        if not isinstance(rid, str) or not http.REQUEST_ID.fullmatch(rid):
            return http.error(400, "invalid request_id")
        if rid in self.active:
            return http.error(409, "request_id is already active")
        # Never park an accepted request behind the HTTP connection pool.
        if len(self.active) >= self.client.connector.limit:
            return http.error(429, "frontend at capacity")
        unavailable = {i for i, replica in enumerate(self.replicas) if not replica.online}
        if len(unavailable) == len(self.replicas):
            return http.error(503, "no available replica")
        if len(tokens) > self.args.page_size * MAX_PAGES:
            return http.error(400, "prompt exceeds routing limit")
        keys = page_keys(tokens[:-1], self.args.page_size)
        choice = self.index.choose(keys[0] if keys else tokens[0], keys, exclude=unavailable)
        url = self.replicas[choice.worker].url + COMPLETIONS
        # A fresh worker ID fences a DELETE already forwarded by this frontend.
        payload["request_id"] = internal = uuid.uuid4().hex
        self.active[rid] = (url, internal, attempt)
        headers = {
            "X-Request-ID": rid, "X-Replica": str(choice.worker),
            "X-Hint-GPU-Pages": str(choice.gpu), "X-Hint-CPU-Pages": str(choice.cpu),
            "X-Hint-Queue": str(choice.queue), "X-Hint-Epoch": str(choice.epoch),
        }
        try:
            async with self.client.post(url, json=payload, allow_redirects=False) as upstream:
                if upstream.status == 200 and upstream.content_type == "text/event-stream":
                    return await relay(request, upstream, headers)
                body = await upstream.json()
                if upstream.status == 200:
                    body["id"] = rid
                return web.json_response(body, headers=headers, status=upstream.status)
        except (aiohttp.ClientError, TimeoutError, ValueError):
            return http.error(502, "worker request failed")
        finally:
            del self.active[rid]

    async def cancel(self, request):
        rid = request.match_info["request_id"]
        if rid not in self.active:
            return http.error(404, "request is no longer active")
        url, internal, attempt = self.active[rid]
        try:
            if http.request_attempt(request) != attempt:
                return http.error(404, "request is no longer active")
        except ValueError as exc:
            return http.error(400, str(exc))
        try:
            async with self.control.delete(f"{url}/{internal}", timeout=3, allow_redirects=False) as r:
                body = await r.json()
                if r.status == 200:
                    body["id"] = rid
                return web.json_response(body, status=r.status)
        except (aiohttp.ClientError, TimeoutError, ValueError):
            return http.error(502, "worker cancellation failed")


async def relay(request, upstream, headers):
    headers.update({"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
    stream = web.StreamResponse(headers=headers)
    await stream.prepare(request)
    try:
        async for line in upstream.content:
            if not line.strip():
                continue
            if line == b"data: [DONE]\n":
                await stream.write(b"data: [DONE]\n\n")
                return stream
            if not line.startswith(b"data: "):
                raise ValueError("invalid SSE record")
            event = json.loads(line[6:])
            if not isinstance(event, dict):
                raise ValueError("invalid SSE payload")
            if "id" in event:
                event["id"] = headers["X-Request-ID"]
            await http.write_sse(stream, event)
        raise ValueError("upstream ended before DONE")
    except (aiohttp.ClientError, TimeoutError, ValueError):
        await http.write_sse(stream, http.error_payload("worker stream interrupted", "server_error"))
        await stream.write(b"data: [DONE]\n\n")
    return stream


def frontend(args):
    if args.model == "mock":
        tokenizer = http.MockTokenizer()
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    app = web.Application(client_max_size=http.MAX_BODY_BYTES)

    async def runtime(app):
        timeout = aiohttp.ClientTimeout(total=None, connect=3, sock_read=120)
        # Keep cancellation and polling independent of occupied streaming connections.
        async with aiohttp.ClientSession(timeout=timeout) as client, aiohttp.ClientSession(
            auto_decompress=False,
        ) as control:
            with Index(args.index, len(args.workers)) as index:
                router = Router(args, index, client, control, tokenizer)
                app.router.add_post(COMPLETIONS, router.complete)
                app.router.add_delete(COMPLETIONS + "/{request_id}", router.cancel)
                app.router.add_get("/health", router.health)
                app.router.add_post("/routing", router.update)
                await router.sync(True)
                polling = asyncio.create_task(router.poll()) if args.poll_ms else None
                try:
                    yield
                finally:
                    if polling:
                        polling.cancel()
                        with suppress(asyncio.CancelledError):
                            await polling

    app.cleanup_ctx.append(runtime)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["worker", "frontend"])
    parser.add_argument("--port", type=http.positive_int, required=True)
    parser.add_argument("--model", default="mock")
    parser.add_argument("--served-model-name")
    parser.add_argument("--page-size", type=http.positive_int, default=16)
    parser.add_argument("--binary")
    parser.add_argument("--allow-gpu-cache-drop", action="store_true", help="enable HiCache GPU-only flush")
    parser.add_argument("--hicache-controller", dest="controller")
    parser.add_argument("--cpu-pages", type=http.positive_int, default=64)
    parser.add_argument("--epoch", type=http.positive_int)
    parser.add_argument("--num-pages", type=http.positive_int, default=256)
    parser.add_argument("--batch-size", type=http.positive_int, default=8)
    parser.add_argument("--chunk-size", type=http.positive_int, default=128)
    parser.add_argument("--mock-delay-ms", type=http.positive_int, default=0)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--index")
    parser.add_argument("--workers", type=http.positive_int, nargs="+", help="ordered worker ports")
    parser.add_argument("--poll-ms", type=int, default=250, help="0 disables automatic polling")
    args = parser.parse_args()
    args.served_model_name = args.served_model_name or Path(args.model).name
    if args.port > 65535:
        parser.error("invalid port")
    if args.allow_gpu_cache_drop and (args.role != "worker" or not args.controller):
        parser.error("--allow-gpu-cache-drop requires a worker with --hicache-controller")
    if args.role == "worker":
        if args.controller:
            if args.model == "mock" or args.batch_size != 1:
                parser.error("HiCache requires Qwen and batch size one")
            if args.num_pages + args.cpu_pages > MAX_PAGES:
                parser.error("combined page count exceeds the routing limit")
            args.execution = "hicache"
            args.chunk_size = args.page_size
        if not args.binary or not args.epoch or args.epoch >= 2**64 or args.num_pages > MAX_PAGES:
            parser.error("workers need --binary, a positive u64 --epoch and at most 65536 pages")
        app = worker(args)
    else:
        if not args.index or not args.workers or len(args.workers) > MAX_WORKERS or args.poll_ms < 0:
            parser.error("frontends need --index, 1 to 256 --workers and nonnegative --poll-ms")
        if len(set(args.workers)) != len(args.workers) or max(args.workers) > 65535 or args.port in args.workers:
            parser.error("invalid worker port list")
        app = frontend(args)
    web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
