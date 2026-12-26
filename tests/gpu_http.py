"""Check an idle Qwen server started with --ignore-eos and 512 pages of 16 tokens."""

import asyncio
import json
import sys

import aiohttp
from transformers import AutoTokenizer

from tests.http_smoke import COMPLETIONS, STREAM, get_json, post, read_event, read_remaining


async def drained(session):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 30
    while True:
        stats = await get_json(session, "GET", "/metrics")
        pool = stats["driver"]
        busy = stats["active_requests"] or stats["forward_in_progress"]
        if not busy and not any(pool[k] for k in ("active", "waiting", "pinned", "committed")):
            assert pool["cached"] + pool["free"] == 512, stats
            return stats
        if loop.time() >= deadline:
            raise TimeoutError(f"server failed to drain: {stats}")
        await asyncio.sleep(0.01)


async def reset(session):
    result = await get_json(session, "POST", "/flush_cache")
    assert result == {"flushed": True}, result
    pool = (await drained(session))["driver"]
    assert pool["free"] == 512 and pool["cached"] == pool["hits"] == 0, pool


async def greedy(session, prompt, count):
    result = await post(session, prompt=prompt, max_tokens=count, temperature=0, ignore_eos=True)
    choice = result["choices"][0]
    assert choice["finish_reason"] == "length", result
    assert result["usage"]["completion_tokens"] == count, result
    if isinstance(prompt, list):
        assert result["usage"]["prompt_tokens"] == len(prompt), result
    return choice["text"]


async def check_reuse(session, tokenizer):
    # Cross a 512-token chunk boundary. A replay still computes the final
    # prompt token, even when the prompt length is an exact page multiple.
    week = " Monday Tuesday Wednesday Thursday Friday Saturday Sunday"
    ids = tokenizer.encode(week * 76 + " Monday Tuesday", add_special_tokens=False)
    assert len(ids) > 512, len(ids)
    texts, hits = [], []
    for phase in ("cold", "warm", "reset"):
        if phase != "warm":
            await reset(session)
        texts.append(await greedy(session, ids, 3))
        hits.append((await drained(session))["driver"]["hits"])
    assert hits == [0, (len(ids) - 1) // 16 * 16, 0], hits
    assert texts[0] == texts[1] == texts[2], texts
    assert texts[0].strip() == "Wednesday Thursday Friday", texts
    return {"prompt_tokens": len(ids), "cold_warm_reset_hits": hits, "equal_text": texts[0]}


async def check_cancel(session):
    before = await drained(session)
    payload = {
        "prompt": "The capital of France is",
        "max_tokens": 4096, "ignore_eos": True, **STREAM,
    }
    async with session.post(COMPLETIONS, json=payload) as response:
        assert response.status == 200, await response.text()
        assert response.content_type == "text/event-stream", response.headers
        request_id = response.headers["X-Request-ID"]
        first = await read_event(response)
        assert first["id"] == request_id, first
        choice = first["choices"][0]
        assert choice["text"] and choice["finish_reason"] is None, first
        result = await get_json(session, "DELETE", f"{COMPLETIONS}/{request_id}")
        assert result == {"id": request_id, "cancelled": True}, result
        events = await read_remaining(response)
    assert all(event["id"] == request_id for event in events), events
    assert events[-1]["choices"] == [], events[-1]
    assert all(e["choices"][0]["finish_reason"] is None for e in events[:-2]), events
    reason = events[-2]["choices"][0]["finish_reason"]
    count = events[-1]["usage"]["completion_tokens"]
    assert reason == "cancelled" and 1 <= count < payload["max_tokens"], events[-2:]

    # Logical cancellation precedes completion of an outstanding GPU write.
    after = await drained(session)
    assert after["cancelled_requests"] == before["cancelled_requests"] + 1, after
    assert after["finished_requests"] == before["finished_requests"], after
    pool = after["driver"]
    return {
        "first_delta": choice["text"], "finish_reason": reason, "tokens": count,
        "forward_in_progress": after["forward_in_progress"],
        "drain": {k: pool[k] for k in ("active", "waiting", "pinned", "committed")},
    }


async def check(url, model_dir):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    async with aiohttp.ClientSession(
        base_url=url.rstrip("/"), timeout=aiohttp.ClientTimeout(total=600)
    ) as session:
        prompt = ("The capital of Italy is Rome. The capital of Japan is Tokyo. "
                  "The capital of France is")
        answer = await greedy(session, prompt, 2)
        assert answer.strip().startswith("Paris"), repr(answer)
        reuse = await check_reuse(session, tokenizer)
        cancellation = await check_cancel(session)
        await reset(session)
        health = await get_json(session, "GET", "/health")
        assert health == {"status": "ok"}, health
        print(json.dumps({
            "capital": answer, "reuse": reuse, "sse": cancellation, "health": health["status"],
        }), flush=True)


if __name__ == "__main__":
    asyncio.run(check(sys.argv[1], sys.argv[2]))
