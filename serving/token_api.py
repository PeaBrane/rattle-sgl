"""Loopback token transport for frontends that own rendering and detokenization."""

import json

from aiohttp import web

from .http_server import REQUEST_ID, SERVICE, error, prompt_tokens


async def generate(request: web.Request) -> web.StreamResponse:
    service = request.app[SERVICE]
    try:
        body = await request.json()
    except web.HTTPRequestEntityTooLarge:
        return error(413, "request body exceeds 1 MiB")
    except (LookupError, RecursionError, ValueError):
        return error(400, "request body must be JSON")
    if not isinstance(body, dict) or body.keys() != {"prompt", "request_id", "max_tokens"}:
        return error(400, "expected prompt, request_id and max_tokens")
    rid, limit = body["request_id"], body["max_tokens"]
    if not isinstance(rid, str) or not REQUEST_ID.fullmatch(rid):
        return error(400, "invalid request_id")
    if not isinstance(body["prompt"], list):
        return error(400, "expected token IDs")
    try:
        tokens = prompt_tokens(body, service.tokenizer)
    except ValueError as exc:
        return error(400, str(exc))
    if type(limit) is not int or limit < 1 or len(tokens) + limit - 1 > service.context_limit:
        return error(400, "invalid output limit or context overflow")
    if service.failed or service.stopping:
        return error(503, "worker unavailable")
    if rid in service.request_ids:
        return error(409, "request_id is already active")
    try:
        completion = service.submit(rid, tokens, limit)
    except Exception:
        service.fail()
        return error(503, "worker unavailable")
    if completion is None:
        return error(429, "request queue is full")
    try:
        stream = web.StreamResponse(headers={
            "Content-Type": "application/x-ndjson", "X-Request-ID": rid,
            "Cache-Control": "no-store",
        })
        await stream.prepare(request)
        count = 0
        while True:
            event = await completion.events.get()
            if event is None:
                # A missing terminal frame is a worker failure, never a successful stop.
                stream.force_close()
                return stream
            if event.token is None and not event.finished:
                continue
            ids = [] if event.token is None else [event.token]
            count += len(ids)
            frame = {"index": 0, "token_ids": ids}
            if event.finished:
                frame.update(finish_reason=event.reason, completion_usage={
                    "prompt_tokens": len(tokens), "completion_tokens": count,
                    "total_tokens": len(tokens) + count,
                })
            await stream.write(json.dumps(frame, separators=(",", ":")).encode() + b"\n")
            if event.finished:
                await stream.write_eof()
                return stream
    finally:
        service.cancel(completion)


def install(app, args):
    mode = getattr(args, "execution", "batch")
    batch_size = args.batch_size if mode == "batch" else 1

    async def info(request):
        service = request.app[SERVICE]
        if service.failed or service.stopping:
            return error(503, "worker unavailable")
        if mode == "spec":
            # Verification sees the whole pending suffix. Drafts spend the same
            # output budget used to enforce the request's context limit.
            step_tokens = service.context_limit
        else:
            chunk_size = args.page_size if mode == "hicache" else args.chunk_size
            step_tokens = min(chunk_size, service.context_limit)
        return web.json_response(dict(
            model=service.model, context_length=service.context_limit,
            batch_size=batch_size, chunk_size=args.chunk_size,
            max_num_batched_tokens=min(batch_size * step_tokens, args.num_pages * args.page_size),
            page_size=args.page_size, num_pages=args.num_pages,
            ignore_eos=service.ignore_eos, vocab_size=len(service.tokenizer),
        ))

    app.router.add_get("/internal/info", info)
    app.router.add_post("/internal/generate", generate)
