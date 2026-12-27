"""Exercise a batch-one Qwen execution adapter through its real loopback HTTP worker."""

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryFile

import aiohttp
from transformers import AutoTokenizer

from tests.http_smoke import COMPLETIONS, STREAM, get_json, post, read_event, read_remaining


COUNT = 18
LONG = 1024


async def ready(session, process):
    while process.returncode is None:
        try:
            assert await get_json(session, "GET", "/health") == {"status": "ok"}
            return
        except aiohttp.ClientConnectorError:
            await asyncio.sleep(0.2)
    raise RuntimeError(f"worker exited during startup ({process.returncode})")


@asynccontextmanager
async def worker(args):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    with TemporaryFile() as log:
        cache_flags = ["--allow-gpu-cache-drop"] if args.mode == "hicache" else []
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "serving.http_server", "--port", str(port),
            "--model", args.model, "--binary", args.scheduler, "--execution", args.mode,
            "--controller", args.controller, "--batch-size", "1", "--num-pages", "96",
            "--page-size", "16", "--ignore-eos", *cache_flags, stdout=log, stderr=log,
        )
        try:
            try:
                async with aiohttp.ClientSession(
                    base_url=f"http://127.0.0.1:{port}", timeout=aiohttp.ClientTimeout(total=420),
                ) as session:
                    await asyncio.wait_for(ready(session, process), 420)
                    yield session
            finally:
                with suppress(ProcessLookupError):
                    process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 30)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()
                    raise
            if process.returncode:
                raise RuntimeError(f"worker exited with code {process.returncode}")
        except BaseException:
            log.seek(max(0, log.tell() - 16384))
            print(log.read().decode(errors="replace"), file=sys.stderr)
            raise


async def drained(session):
    deadline = asyncio.get_running_loop().time() + 60
    while True:
        metrics = await get_json(session, "GET", "/metrics")
        pool = metrics["driver"]
        busy = metrics["active_requests"] or metrics["forward_in_progress"]
        if not busy and not any(pool[k] for k in ("active", "waiting", "pinned", "committed")):
            return metrics
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(f"worker did not drain: {metrics}")
        await asyncio.sleep(0.02)


def usage(prompt, n):
    return {"prompt_tokens": len(prompt), "completion_tokens": n, "total_tokens": len(prompt) + n}


async def generate(session, prompt, rid):
    plain = await post(session, prompt=prompt, request_id=rid, max_tokens=COUNT)
    assert plain["id"] == rid and plain["usage"] == usage(prompt, COUNT), plain
    choice, = plain["choices"]
    assert choice["finish_reason"] == "length", plain
    return choice["text"]


async def check_completions(session, prompt, text):
    assert await generate(session, prompt, "warm") == text
    await drained(session)
    async with session.post(COMPLETIONS, json={"prompt": prompt, "max_tokens": COUNT, **STREAM}) as r:
        assert r.status == 200, await r.text()
        assert r.content_type == "text/event-stream", r.headers
        events = await read_remaining(r)
        assert all(event["id"] == r.headers["X-Request-ID"] for event in events)
    assert events[-1]["choices"] == [] and events[-1]["usage"] == usage(prompt, COUNT), events[-1]
    choices = [event["choices"][0] for event in events[:-1]]
    assert choices[-1]["finish_reason"] == "length", choices
    assert all(choice["finish_reason"] is None for choice in choices[:-1]), choices
    assert "".join(choice["text"] for choice in choices) == text, choices
    return len(choices)


async def check_cancel(session, prompt, text):
    before = await drained(session)
    rid = "cancel"
    payload = {"prompt": prompt, "request_id": rid, "max_tokens": LONG}
    async with session.post(COMPLETIONS, json={**payload, **STREAM}) as r:
        assert r.status == 200, await r.text()
        first = await read_event(r)
        assert first["id"] == rid and first["choices"][0]["text"], first
        assert text.startswith(first["choices"][0]["text"]), first
        assert first["choices"][0]["finish_reason"] is None, first
        await get_json(session, "POST", COMPLETIONS, status=429, json={"prompt": "busy", "max_tokens": 1})
        cancel = await get_json(session, "DELETE", f"{COMPLETIONS}/{rid}")
        assert cancel == {"id": rid, "cancelled": True}, cancel
        rest = await read_remaining(r)
    assert all(event["id"] == rid for event in rest)
    assert rest[-2]["choices"][0]["finish_reason"] == "cancelled" and not rest[-1]["choices"], rest
    delivered = rest[-1]["usage"]["completion_tokens"]
    assert 1 <= delivered < LONG and rest[-1]["usage"] == usage(prompt, delivered), rest[-1]
    after = await drained(session)
    assert after["submitted_requests"] == before["submitted_requests"] + 1, after
    assert after["cancelled_requests"] == before["cancelled_requests"] + 1, after
    assert after["finished_requests"] == before["finished_requests"], after
    assert await generate(session, prompt, rid) == text

    # Drop the stream without DELETE and reuse the same public ID after drain.
    before = await drained(session)
    async with session.post(COMPLETIONS, json={**payload, **STREAM}) as r:
        assert r.status == 200, await r.text()
        first = await read_event(r)
        choice, = first["choices"]
        assert first["id"] == rid and choice["finish_reason"] is None, first
        assert choice["text"] and text.startswith(choice["text"]), first
        r.close()
    after = await drained(session)
    assert after["cancelled_requests"] == before["cancelled_requests"] + 1, after
    assert after["finished_requests"] == before["finished_requests"], after
    assert await generate(session, prompt, rid) == text
    return delivered


async def check(session, mode, tokenizer):
    initial = await drained(session)
    assert initial["execution"]["mode"] == mode, initial
    pages = initial["driver"]["free"]
    assert pages > 0 and initial["driver"]["cached"] == 0, initial
    week = " Monday Tuesday Wednesday Thursday Friday Saturday Sunday"
    prompt = tokenizer.encode(week * 6, add_special_tokens=False)[:31]
    assert len(prompt) == 31
    text = await generate(session, prompt, "cold")
    assert text.strip(), text
    cold = await drained(session)
    assert cold["driver"]["hits"] == 0, cold
    chunks = await check_completions(session, prompt, text)
    warm = await drained(session)
    # One full page reused by each of the JSON and SSE requests.
    assert warm["driver"]["hits"] == 32, warm
    stats = warm["execution"]["stats"]
    report = dict(mode=mode, text=text, sse_chunks=chunks,
                  warm_hits=warm["driver"]["hits"], warm_stats=stats)
    if mode == "spec":
        assert stats["proposed"] > 0, stats
    elif mode == "hicache":
        assert stats["spills"] > 0, stats
        await get_json(session, "POST", "/internal/drop_gpu")
        dropped = await drained(session)
        assert dropped["driver"]["cached"] == 0, dropped
        assert await generate(session, prompt, "restored") == text
        restored = await drained(session)
        counters = restored["execution"]["stats"]
        assert counters["restores"] > stats["restores"], counters
        report.update(restored_stats=counters, restored_text_match=True)

    delivered = await check_cancel(session, prompt, text)
    before_flush = await drained(session)
    assert before_flush["cancelled_requests"] == 2, before_flush
    await get_json(session, "POST", "/flush_cache")
    flushed = await drained(session)
    empty = flushed["driver"]
    assert empty["cached"] == empty["hits"] == 0 and empty["free"] == pages, empty
    assert await generate(session, prompt, "recompute") == text
    final = await drained(session)
    driver = final["driver"]
    assert driver["hits"] == 0 and driver["cached"] + driver["free"] == pages, driver
    if mode == "hicache":
        assert final["execution"]["stats"]["restores"] == flushed["execution"]["stats"]["restores"], final
    assert final["execution"]["mode"] == mode, final
    assert await get_json(session, "GET", "/health") == {"status": "ok"}
    report.update(busy_status=429, tokens_before_delete=delivered, delete_recovery=True,
                  disconnect_recovery=True, recompute_text_match=True, final=final)
    return report


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("scheduler")
    parser.add_argument("mode", choices=("pd", "hicache", "spec"))
    parser.add_argument("controller")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    async with worker(args) as session:
        report = await check(session, args.mode, tokenizer)
    evidence = Path("results") / f"worker_{args.mode}.json"
    evidence.parent.mkdir(exist_ok=True)
    evidence.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    asyncio.run(main())
