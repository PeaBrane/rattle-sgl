"""Local HTTP adapter for the Rattle completion scheduler."""

import argparse
import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import count
import json
import logging
from pathlib import Path
import re
import time
from typing import Protocol
import uuid

from aiohttp import web

from .driver import Driver, Event, Mock, Row


LOG = logging.getLogger(__name__)
MAX_BODY_BYTES = 1024 * 1024
REQUEST_ID = re.compile(r"[a-zA-Z0-9_-]{1,64}")
REQUEST_FIELDS = {
    "ignore_eos", "max_tokens", "model", "prompt", "request_id", "stream",
    "stream_options", "temperature",
}


class Tokenizer(Protocol):
    def __len__(self) -> int: ...

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...

    def decode(
        self, tokens: list[int], *, skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str: ...


class MockTokenizer:
    def __len__(self) -> int:
        return 128

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        return list(text.encode("ascii"))

    def decode(
        self, tokens: list[int], *, skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        return bytes(tokens).decode("ascii")


@dataclass(slots=True)
class Completion:
    id: str
    rid: int
    prompt_tokens: int
    events: asyncio.Queue[Event | None] = field(default_factory=asyncio.Queue)
    attempt: str | None = None


def request_attempt(request):
    values = request.headers.getall("X-Rattle-Attempt", [])
    if not values:
        return None
    if len(values) != 1 or not REQUEST_ID.fullmatch(values[0]):
        raise ValueError("invalid X-Rattle-Attempt")
    return values[0]


class Serving:
    def __init__(
        self, driver: Driver, tokenizer: Tokenizer, context_limit: int,
        args: argparse.Namespace,
    ):
        self.driver = driver
        self.tokenizer = tokenizer
        self.model = args.served_model_name or Path(args.model).name
        self.context_limit = context_limit
        self.ignore_eos = args.ignore_eos or args.model == "mock"
        self.active: dict[int, Completion] = {}
        self.request_ids: dict[str, int] = {}
        self.next_rid = count(1)
        self.wake = asyncio.Event()
        self.failed = False
        self.stopping = False
        self.forward_in_progress = False
        self.forward_batches = 0
        self.max_batch_rows = 0
        self.submitted_requests = 0
        self.finished_requests = 0
        self.cancelled_requests = 0
        self.observers: list[Callable[[list[int] | None], None]] = []

    def observe(self, prompt: list[int] | None) -> None:
        for observer in tuple(self.observers):
            try:
                observer(prompt)
            except Exception:
                # Cache hints must never change the outcome of an admitted request.
                LOG.exception("disabled cache observer")
                self.observers.remove(observer)

    def metrics(self) -> dict:
        return {"driver": self.driver.stats(), "forward_batches": self.forward_batches,
                "max_batch_rows": self.max_batch_rows}

    async def inspect_cache(self, probe):
        return probe(self.driver)

    async def flush(self) -> bool:
        if self.active or self.forward_in_progress or not self.driver.flush():
            return False
        self.observe(None)
        return True

    def submit(self, request_id: str, tokens: list[int], limit: int) -> Completion | None:
        rid = next(self.next_rid)
        if not self.driver.submit(rid, tokens, limit):
            return None
        completion = Completion(request_id, rid, len(tokens))
        self.active[rid] = completion
        self.request_ids[request_id] = rid
        self.submitted_requests += 1
        if self.observers:
            self.observe(tokens)
        self.wake.set()
        return completion

    def cancel(self, completion: Completion) -> bool:
        if completion.rid not in self.active:
            return False
        try:
            if not self.driver.cancel(completion.rid):
                raise RuntimeError(f"driver rejected cancellation of request {completion.rid}")
        except Exception:
            self.fail()
            return False
        self.publish(Event(rid=completion.rid, token=None, finished=True, reason="cancelled"))
        self.wake.set()
        return True

    async def confirm_cancel(self, completion: Completion) -> bool:
        return self.cancel(completion)

    def publish(self, event: Event) -> None:
        completion = self.active.get(event.rid)
        if completion is None:
            return
        if event.finished:
            del self.active[event.rid]
            del self.request_ids[completion.id]
            if event.reason == "cancelled":
                self.cancelled_requests += 1
                # The event loop owns this queue. A slow writer can already
                # have a write in flight, but it must not start another token.
                while not completion.events.empty():
                    completion.events.get_nowait()
            else:
                self.finished_requests += 1
        completion.events.put_nowait(event)

    def fail(self) -> None:
        LOG.exception("serving worker failed")
        self.failed = True
        for completion in self.active.values():
            completion.events.put_nowait(None)
        self.active.clear()
        self.request_ids.clear()
        self.wake.set()

    async def run(
        self, executor: ThreadPoolExecutor, forward: Callable[[list[Row]], list[int]],
    ) -> None:
        loop = asyncio.get_running_loop()
        try:
            while not self.failed and not self.stopping:
                self.wake.clear()
                rows = self.driver.plan()
                if not rows:
                    if self.active:
                        raise RuntimeError("driver has active requests but no runnable rows")
                    await self.wake.wait()
                    continue

                self.forward_in_progress = True
                try:
                    results = await loop.run_in_executor(executor, forward, rows)
                finally:
                    self.forward_in_progress = False
                if self.failed:
                    return
                for event in self.driver.complete(rows, results):
                    self.publish(event)
                self.forward_batches += 1
                self.max_batch_rows = max(self.max_batch_rows, len(rows))
        except Exception:
            self.fail()


SERVICE = web.AppKey("service", Serving)


def error_payload(message: str, kind: str = "invalid_request_error") -> dict:
    return {"error": {"message": message, "type": kind}}


def error(status: int, message: str) -> web.Response:
    kind = "server_error" if status >= 500 else "invalid_request_error"
    return web.json_response(error_payload(message, kind), status=status)


def prompt_tokens(payload: dict, tokenizer: Tokenizer) -> list[int]:
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
    elif isinstance(prompt, list):
        vocab_size = len(tokenizer)
        if any(type(token) is not int or not 0 <= token < vocab_size for token in prompt):
            raise ValueError("prompt contains an invalid token ID")
        tokens = prompt
    else:
        raise ValueError("prompt must be a string or an array of token IDs")
    if not tokens:
        raise ValueError("prompt must contain at least one token")
    return tokens


def decode(tokenizer: Tokenizer, tokens: list[int]) -> str:
    return tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def usage(completion: Completion, generated: list[int]) -> dict[str, int]:
    return {
        "prompt_tokens": completion.prompt_tokens,
        "completion_tokens": len(generated),
        "total_tokens": completion.prompt_tokens + len(generated),
    }


def choice(text: str, reason: str | None) -> dict:
    return {"text": text, "index": 0, "logprobs": None, "finish_reason": reason}


async def write_sse(response: web.StreamResponse, event: dict) -> None:
    await response.write(f"data: {json.dumps(event)}\n\n".encode())


async def stream_completion(
    request: web.Request, service: Serving, completion: Completion, base: dict,
    include_usage: bool,
) -> web.StreamResponse:
    response = web.StreamResponse(headers={
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "X-Request-ID": completion.id,
    })
    generated: list[int] = []
    sent = ""
    try:
        await response.prepare(request)
        while True:
            event = await completion.events.get()
            if event is None:
                await write_sse(response, error_payload("serving worker failed", "server_error"))
                break
            if event.token is None and not event.finished:
                continue
            if event.token is not None:
                generated.append(event.token)
            # A cancellation cannot flush a character withheld by the previous delta.
            current = sent if event.reason == "cancelled" else decode(service.tokenizer, generated)
            if not event.finished:
                # Byte-level tokenizers may end a partial UTF-8 character with U+FFFD.
                current = current.rstrip("\ufffd")
            if not current.startswith(sent):
                await write_sse(response, error_payload("tokenizer changed streamed text", "server_error"))
                break
            delta = current[len(sent):]
            if delta or event.finished:
                chunk = {**base, "choices": [choice(delta, event.reason or None)]}
                if include_usage:
                    chunk["usage"] = None
                await write_sse(response, chunk)
                sent = current
            if event.finished:
                if include_usage:
                    await write_sse(response, {**base, "choices": [], "usage": usage(completion, generated)})
                break
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
    except ConnectionError:
        pass
    return response


async def json_completion(service: Serving, completion: Completion, base: dict) -> web.Response:
    generated: list[int] = []
    while True:
        event = await completion.events.get()
        if event is None:
            return error(503, "serving worker failed")
        if event.token is not None:
            generated.append(event.token)
        if event.finished:
            text = "" if event.reason == "cancelled" else decode(service.tokenizer, generated)
            return web.json_response({
                **base, "choices": [choice(text, event.reason)],
                "usage": usage(completion, generated),
            }, headers={"X-Request-ID": completion.id})


async def complete(request: web.Request) -> web.StreamResponse:
    service = request.app[SERVICE]
    if service.failed:
        return error(503, "serving worker failed")
    try:
        payload = await request.json()
    except web.HTTPRequestEntityTooLarge:
        return error(413, "request body exceeds 1 MiB")
    except (LookupError, RecursionError, ValueError):
        return error(400, "request body must be JSON")
    if not isinstance(payload, dict):
        return error(400, "request body must be a JSON object")
    unsupported = payload.keys() - REQUEST_FIELDS
    if unsupported:
        return error(400, f"unsupported parameter {min(unsupported)[:64]!r}")
    if payload.get("model", service.model) != service.model:
        return error(400, f"model must be {service.model!r}")
    temperature = payload.get("temperature", 0)
    if type(temperature) not in (int, float) or temperature != 0:
        return error(400, "temperature must be zero")
    if "ignore_eos" in payload and (
        type(payload["ignore_eos"]) is not bool or payload["ignore_eos"] != service.ignore_eos
    ):
        return error(400, "ignore_eos must match the server configuration")
    stream = payload.get("stream", False)
    if type(stream) is not bool:
        return error(400, "stream must be a boolean")
    stream_options = payload.get("stream_options", {})
    if not isinstance(stream_options, dict) or stream_options.keys() - {"include_usage"}:
        return error(400, "stream_options supports only include_usage")
    include_usage = stream_options.get("include_usage", False)
    if type(include_usage) is not bool or ("stream_options" in payload and not stream):
        return error(400, "stream_options requires stream and a boolean include_usage")
    limit = payload.get("max_tokens", 16)
    if type(limit) is not int or limit < 1:
        return error(400, "max_tokens must be a positive integer")
    request_id = payload["request_id"] if "request_id" in payload else f"cmpl-{uuid.uuid4().hex}"
    if not isinstance(request_id, str) or REQUEST_ID.fullmatch(request_id) is None:
        return error(400, "request_id must be 1 to 64 letters, digits, underscores, or hyphens")
    try:
        attempt = request_attempt(request)
        tokens = prompt_tokens(payload, service.tokenizer)
    except ValueError as exc:
        return error(400, str(exc))
    if len(tokens) + limit - 1 > service.context_limit:
        return error(400, f"request exceeds the {service.context_limit}-token context limit")
    if service.failed:
        return error(503, "serving worker failed")
    if request_id in service.request_ids:
        return error(409, "request_id is already active")
    try:
        completion = service.submit(request_id, tokens, limit)
    except Exception:
        service.fail()
        return error(503, "serving worker failed")
    if completion is None:
        return error(429, "request queue is full")
    completion.attempt = attempt
    base = {
        "id": request_id, "object": "text_completion", "created": int(time.time()),
        "model": service.model,
    }
    try:
        if stream:
            return await stream_completion(request, service, completion, base, include_usage)
        return await json_completion(service, completion, base)
    finally:
        service.cancel(completion)


async def cancel(request: web.Request) -> web.Response:
    service = request.app[SERVICE]
    request_id = request.match_info["request_id"]
    rid = service.request_ids.get(request_id)
    try:
        attempt = request_attempt(request)
    except ValueError as exc:
        return error(400, str(exc))
    if rid is not None and service.active[rid].attempt == attempt:
        if await service.confirm_cancel(service.active[rid]):
            return web.json_response({"id": request_id, "cancelled": True})
    if service.failed:
        return error(503, "serving worker failed")
    return error(404, "request is no longer active")


async def health(request: web.Request) -> web.Response:
    service = request.app[SERVICE]
    if service.failed:
        return error(503, "serving worker failed")
    return web.json_response({"status": "ok"})


async def flush_cache(request: web.Request) -> web.Response:
    service = request.app[SERVICE]
    if service.failed:
        return error(503, "serving worker failed")
    try:
        if not await service.flush():
            if service.failed:
                return error(503, "serving worker failed")
            return error(409, "cache can be flushed only while the server is idle")
    except Exception:
        service.fail()
        return error(503, "serving worker failed")
    return web.json_response({"flushed": True})


async def metrics(request: web.Request) -> web.Response:
    service = request.app[SERVICE]
    try:
        counters = service.metrics() if not service.failed else {"driver": {}}
    except Exception:
        service.fail()
        counters = {"driver": {}}
    return web.json_response({
        "active_requests": len(service.active),
        "submitted_requests": service.submitted_requests,
        "finished_requests": service.finished_requests,
        "cancelled_requests": service.cancelled_requests,
        "forward_in_progress": service.forward_in_progress,
        **counters,
    }, status=503 if service.failed else 200)


def load_backend(args: argparse.Namespace) -> tuple[Callable[[list[Row]], list[int]], Tokenizer, int]:
    context_limit = args.num_pages * args.page_size
    if args.model == "mock":
        mock = Mock(args.num_pages, args.page_size)
        if not args.mock_delay_ms:
            return mock.forward, MockTokenizer(), context_limit

        def forward(rows: list[Row]) -> list[int]:
            time.sleep(args.mock_delay_ms / 1000)
            return mock.forward(rows)

        return forward, MockTokenizer(), context_limit

    from transformers import AutoTokenizer

    from .qwen import Qwen

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = Qwen(args.model, args.num_pages, args.page_size)
    return model.forward, tokenizer, min(context_limit, model.max_context)


def application(args: argparse.Namespace) -> web.Application:
    async def runtime(app: web.Application):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="model") as executor:
            loop = asyncio.get_running_loop()
            forward, tokenizer, context_limit = await loop.run_in_executor(executor, load_backend, args)
            driver = Driver(args.binary, args.num_pages, args.page_size, args.batch_size, args.chunk_size)
            service = Serving(driver, tokenizer, context_limit, args)
            driver.eos = set() if service.ignore_eos else {151643, 151645}
            app[SERVICE] = service
            worker = asyncio.create_task(service.run(executor, forward))
            try:
                yield
            finally:
                service.stopping = True
                service.wake.set()
                try:
                    await worker
                finally:
                    driver.close()

    app = web.Application(client_max_size=MAX_BODY_BYTES)
    if getattr(args, "execution", "batch") != "batch":
        from . import serialized

        serialized.install(app, args)
    else:
        app.cleanup_ctx.append(runtime)
    app.router.add_post("/v1/completions", complete)
    app.router.add_delete("/v1/completions/{request_id}", cancel)
    app.router.add_post("/flush_cache", flush_cache)
    app.router.add_get("/health", health)
    app.router.add_get("/metrics", metrics)
    if getattr(args, "chat", False):
        from . import chat

        chat.install(app)
    return app


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, help="path to the compiled Rattle driver")
    parser.add_argument("--model", required=True, help="local Qwen3 model directory or 'mock'")
    parser.add_argument("--served-model-name", help="model name advertised by the API")
    parser.add_argument("--port", type=positive_int, default=8000)
    parser.add_argument("--num-pages", type=positive_int, default=256)
    parser.add_argument("--page-size", type=positive_int, default=16)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--chunk-size", type=positive_int, default=128)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--allow-gpu-cache-drop", action="store_true", help="enable HiCache GPU-only flush")
    parser.add_argument("--chat", action="store_true", help="enable Qwen chat completions")
    parser.add_argument("--execution", choices=("batch", "pd", "hicache", "spec"), default="batch")
    parser.add_argument("--controller", help="checked executable for the selected execution mode")
    parser.add_argument("--cpu-pages", type=positive_int, default=64)
    parser.add_argument("--mock-delay-ms", type=int, default=0, help="delay each mock forward for tests")
    args = parser.parse_args()
    if args.execution != "batch":
        if not args.controller or args.batch_size != 1 or args.model == "mock":
            parser.error("single-slot execution requires --controller, --batch-size 1 and Qwen")
        if args.execution == "hicache":
            args.chunk_size = args.page_size
    elif args.controller:
        parser.error("--controller requires a single-slot execution mode")
    if args.allow_gpu_cache_drop and args.execution != "hicache":
        parser.error("--allow-gpu-cache-drop requires --execution hicache")
    if args.chat and (args.ignore_eos or args.model == "mock"):
        parser.error("--chat requires Qwen with EOS enabled")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.mock_delay_ms < 0 or (args.mock_delay_ms and args.model != "mock"):
        parser.error("--mock-delay-ms requires the mock model and a nonnegative delay")
    web.run_app(application(args), host="127.0.0.1", port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    # Extensions import SERVICE by identity. Use the same module instance under -m.
    from .http_server import main as serve

    serve()
