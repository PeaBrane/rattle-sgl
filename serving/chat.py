"""Opt-in, loopback Chat Completions adapter. Tool execution stays with the client."""

from collections.abc import Awaitable, Callable, Iterator
from dataclasses import replace
import time
import uuid

from aiohttp import web

from .http_server import (
    REQUEST_ID, SERVICE, Completion, Serving, cancel, error, error_payload, request_attempt, usage, write_sse,
)
from .tool_calls import ToolError, ToolPolicy, parse_object, parse_reply, prepare_chat, visible_prefix


FIELDS = {
    "max_completion_tokens", "max_tokens", "messages", "model", "n", "parallel_tool_calls",
    "request_id", "store", "stream", "stream_options", "temperature", "tool_choice", "tools",
}


def options(payload: dict, service: Serving) -> tuple[str, bool, bool]:
    unsupported = payload.keys() - FIELDS
    if unsupported:
        raise ValueError(f"unsupported parameter {min(unsupported)[:64]!r}")
    if payload.get("model", service.model) != service.model:
        raise ValueError(f"model must be {service.model!r}")
    temperature = payload.get("temperature", 0)
    if type(temperature) not in (int, float) or temperature != 0:
        raise ValueError("temperature must be zero")
    n = payload.get("n", 1)
    if type(n) is not int or n != 1:
        raise ValueError("only n=1 is supported")
    if payload.get("store", False) is not False:
        raise ValueError("store must be false")
    stream = payload.get("stream", False)
    if type(stream) is not bool:
        raise ValueError("stream must be a boolean")
    opts = payload.get("stream_options", {})
    if not isinstance(opts, dict) or opts.keys() - {"include_usage"}:
        raise ValueError("stream_options supports only include_usage")
    include_usage = opts.get("include_usage", False)
    if type(include_usage) is not bool or ("stream_options" in payload and not stream):
        raise ValueError("stream_options requires stream and a boolean include_usage")
    request_id = payload.get("request_id", f"chatcmpl-{uuid.uuid4().hex}")
    if not isinstance(request_id, str) or REQUEST_ID.fullmatch(request_id) is None:
        raise ValueError("request_id must be 1 to 64 letters, digits, underscores, or hyphens")
    return request_id, stream, include_usage


def output_limit(payload: dict, remaining: int) -> int:
    if "max_tokens" in payload and "max_completion_tokens" in payload:
        raise ValueError("specify only one output token limit")
    limit = payload.get("max_tokens", payload.get("max_completion_tokens", min(512, remaining)))
    if remaining <= 0:
        raise ValueError("prompt exceeds the context limit")
    if type(limit) is not int or limit < 1:
        raise ValueError("output token limit must be a positive integer")
    if limit > remaining:
        raise ValueError("request exceeds the context limit")
    return limit


def call_deltas(calls: list[dict]) -> Iterator[dict]:
    for index, call in enumerate(calls):
        function = call["function"]
        yield {"tool_calls": [{
            "index": index, "id": call["id"], "type": "function",
            "function": {"name": function["name"], "arguments": ""},
        }]}
        arguments = function["arguments"]
        for start in range(0, len(arguments), 64):
            yield {"tool_calls": [{
                "index": index, "function": {"arguments": arguments[start:start + 64]},
            }]}


class GenerationError(Exception):
    def __init__(self, status: int, kind: str, message: str):
        super().__init__(message)
        self.status = status
        self.payload = error_payload(message, kind)


async def read_reply(
    service: Serving, completion: Completion, policy: ToolPolicy,
    emit: Callable[[dict], Awaitable[None]] | None,
) -> tuple[dict, str, dict]:
    generated: list[int] = []
    sent = ""

    async def send_text(current: str) -> None:
        nonlocal sent
        if not current.startswith(sent):
            raise GenerationError(502, "server_error", "tokenizer changed streamed text")
        if emit is not None and current != sent:
            await emit({"content": current[len(sent):]})
            sent = current

    while True:
        event = await completion.events.get()
        if event is None:
            raise GenerationError(503, "server_error", "serving worker failed")
        if event.reason == "cancelled":
            raise GenerationError(409, "request_cancelled", "request cancelled")
        if event.finished and event.reason not in ("stop", "length"):
            raise GenerationError(502, "server_error", "unknown terminal event")
        if event.token is not None:
            generated.append(event.token)
        # A malformed later call or cancellation invalidates the whole batch.
        if not event.finished and (event.token is None or emit is None or policy.enabled):
            continue
        text = service.tokenizer.decode(
            generated, skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )
        if event.finished:
            break
        await send_text(visible_prefix(text.rstrip("\ufffd")))

    try:
        content, calls = parse_reply(text, policy, truncated=event.reason == "length")
    except ToolError as exc:
        raise GenerationError(422, "invalid_model_output", str(exc)) from exc
    await send_text(content or "")
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    reason = "tool_calls" if calls else event.reason
    return message, reason, usage(completion, generated)


async def respond(
    request: web.Request, service: Serving, completion: Completion,
    policy: ToolPolicy, stream: bool, include_usage: bool,
) -> web.StreamResponse:
    base = {
        "id": completion.id, "created": int(time.time()), "model": service.model,
        "object": "chat.completion.chunk" if stream else "chat.completion",
    }
    headers = {"X-Request-ID": completion.id}
    if not stream:
        try:
            message, reason, counts = await read_reply(service, completion, policy, None)
        except GenerationError as exc:
            return web.json_response(exc.payload, status=exc.status, headers=headers)
        choice = {"index": 0, "message": message, "finish_reason": reason}
        return web.json_response({**base, "choices": [choice], "usage": counts}, headers=headers)

    response = web.StreamResponse(headers={
        **headers, "Content-Type": "text/event-stream", "Cache-Control": "no-store",
    })

    async def chunk(delta: dict, reason: str | None = None) -> None:
        choice = {"index": 0, "delta": delta, "finish_reason": reason}
        data = {**base, "choices": [choice]}
        if include_usage:
            data["usage"] = None
        await write_sse(response, data)

    await response.prepare(request)
    await chunk({"role": "assistant"})
    try:
        message, reason, counts = await read_reply(service, completion, policy, chunk)
        for delta in call_deltas(message.get("tool_calls", [])):
            await chunk(delta)
        await chunk({}, reason)
        if include_usage:
            await write_sse(response, {**base, "choices": [], "usage": counts})
    except GenerationError as exc:
        await write_sse(response, exc.payload)
    await response.write(b"data: [DONE]\n\n")
    await response.write_eof()
    return response


async def complete(request: web.Request) -> web.StreamResponse:
    service = request.app[SERVICE]
    if service.failed or service.stopping:
        return error(503, "serving worker unavailable")
    if service.ignore_eos:
        return error(400, "chat requires a Qwen model with EOS enabled")
    try:
        payload = await request.json(loads=parse_object)
    except web.HTTPRequestEntityTooLarge:
        return error(413, "request body exceeds 1 MiB")
    except (LookupError, RecursionError, ValueError):
        return error(400, "request body must be a valid JSON object")
    try:
        attempt = request_attempt(request)
        request_id, stream, include_usage = options(payload, service)
        tokens, policy = prepare_chat(service.tokenizer, payload)
        if policy.required and not policy.parallel:
            # Force only the opening syntax. The model supplies the name, arguments and close.
            prefix = '<tool_call>\n{"name": "'
            tokens = [*tokens, *service.tokenizer.encode(prefix, add_special_tokens=False)]
            policy = replace(policy, prefill=prefix)
        limit = output_limit(payload, service.context_limit - len(tokens) + 1)
    except ValueError as exc:
        return error(400, str(exc))
    if service.failed or service.stopping:
        return error(503, "serving worker unavailable")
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
    try:
        return await respond(request, service, completion, policy, stream, include_usage)
    finally:
        service.cancel(completion)


def install(app: web.Application) -> None:
    app.router.add_post("/v1/chat/completions", complete)
    app.router.add_delete("/v1/chat/completions/{request_id}", cancel)
