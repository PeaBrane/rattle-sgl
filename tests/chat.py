"""Loopback chat with scripted bytes, optionally through the checked scheduler."""

import argparse
import asyncio
from contextlib import nullcontext
import json
import threading
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

from serving import http_server
from serving.driver import Event, Row
from tests.http_smoke import STREAM, get_json, read_event, read_remaining


CHAT = "/v1/chat/completions"
TOOL = {"type": "function", "function": {
    "name": "lookup_fixture", "description": "Look up a record.", "strict": True,
    "parameters": {
        "type": "object", "properties": {"record": {"type": "string"}},
        "required": ["record"], "additionalProperties": False,
    },
}}
CALL = '<tool_call>\n{"name":"lookup_fixture","arguments":{"record":"x"}}\n</tool_call>'
LONG = "y" * 90
SCRIPTS = {
    "pair": CALL + "\n" + CALL.replace('"x"', f'"{LONG}"'),
    "one": CALL,
    "forced": CALL.split('{"name":"', 1)[1],
    "pause": CALL,
    "bad": CALL + "\n<tool_call>{broken}</tool_call>",
    "wrong": CALL.replace("lookup_fixture", "undeclared"),
    "plain": "<think>private</think>\n\n東京!",
    "answer": "The result is S7.",
    "short": "abcdef",
}
NAMES = list(SCRIPTS)
PROMPT_SIZE = 19
PAGES, WIDTH = 128, 16


class Fixture:
    """The final prompt token selects a byte stream. Earlier chunks return poison."""

    def __init__(self):
        self.pending = {}
        self.paused = threading.Event()
        self.resume = threading.Event()

    def apply_chat_template(
        self, messages, *, tools, tokenize, add_generation_prompt, enable_thinking, return_dict,
    ):
        assert tokenize and add_generation_prompt and not enable_thinking and not return_dict
        key = messages[-1]["content"]
        if messages[-1]["role"] == "tool":
            assert messages[-2]["role"] == "assistant" and messages[-2]["tool_calls"]
            assert key == "S7"
            key = "answer"
        return [512] * (PROMPT_SIZE - 1) + [1024 + NAMES.index(key)]

    def decode(self, tokens, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return bytes(tokens).decode("utf-8", errors="replace")

    def encode(self, text, *, add_special_tokens):
        assert text == '<tool_call>\n{"name": "' and not add_special_tokens
        return [1024 + NAMES.index("forced")]

    def next_token(self, row):
        last = row.tokens[-1]
        if last == 512:
            return ord("!")
        if last >= 1024:
            self.pending[row.rid] = (NAMES[last - 1024], 0)
        key, pos = self.pending[row.rid]
        data = SCRIPTS[key].encode()
        if pos < len(data):
            self.pending[row.rid] = (key, pos + 1)
            return data[pos]
        if key == "pause":
            self.paused.set()
            assert self.resume.wait(10), "timed out waiting for cancellation"
        return 151645

    def forward(self, rows):
        return [self.next_token(row) for row in rows]


class ScriptDriver:
    """Minimal event source for machines without a Linux Rattle executable."""

    def __init__(self, *_):
        self.requests = {}

    def submit(self, rid, tokens, limit):
        self.requests[rid] = (tokens, limit)
        return True

    def cancel(self, rid):
        return self.requests.pop(rid, None) is not None

    def plan(self):
        return [Row(rid, 1, 0, [], tokens) for rid, (tokens, _) in self.requests.items()]

    def complete(self, rows, results):
        for row, token in zip(rows, results, strict=True):
            request = self.requests.pop(row.rid, None)
            if request is None:
                continue
            if token in self.eos:
                yield Event(row.rid, None, True, "stop")
                continue
            remaining = request[1] - 1
            if remaining:
                self.requests[row.rid] = ([token], remaining)
            yield Event(row.rid, token, not remaining, "" if remaining else "length")

    def close(self):
        assert not self.requests


def payload(key, **kwargs):
    return {"model": "fixture", "messages": [{"role": "user", "content": key}], **kwargs}


async def checks(client, service):
    for bad in (
        {"max_tokens": 2, "max_completion_tokens": 2}, {"max_tokens": WIDTH * PAGES},
        {"temperature": 1}, {"n": True}, {"model": "other"}, {"store": True},
        {"stream_options": {}}, {"stream": True, "stream_options": {"include_usage": 1}},
    ):
        await get_json(client, "POST", CHAT, 400, json=payload("plain", **bad))
    await get_json(client, "POST", CHAT, 400, data='{"messages":[],"messages":[]}')
    assert service.submitted_requests == 0

    async with client.post(CHAT, json=payload("plain", **STREAM)) as response:
        events = await read_remaining(response)
        assert all(event["id"] == response.headers["X-Request-ID"] for event in events)
    content = [e["choices"][0]["delta"]["content"] for e in events[:-1]
               if "content" in e["choices"][0]["delta"]]
    assert "".join(content) == "東京!" and len(content) > 1, events
    assert events[-2]["choices"][0]["finish_reason"] == "stop"
    assert events[-1]["usage"]["completion_tokens"] == len(SCRIPTS["plain"].encode())
    short = await get_json(client, "POST", CHAT, json=payload("short", max_completion_tokens=3))
    assert short["choices"][0]["message"]["content"] == "abc"
    assert short["choices"][0]["finish_reason"] == "length"


async def tools(client):
    first = payload("one", tools=[TOOL], tool_choice={"type": "function", "function": {
        "name": "lookup_fixture",
    }}, parallel_tool_calls=False, temperature=0, store=False, max_tokens=128)
    second = payload("pair", tools=[TOOL], parallel_tool_calls=True, **STREAM)
    plain, response = await asyncio.gather(
        get_json(client, "POST", CHAT, json=first), client.post(CHAT, json=second),
    )
    choice = plain["choices"][0]
    assert plain["object"] == "chat.completion" and choice["finish_reason"] == "tool_calls"
    message = choice["message"]
    call, = message["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == {"record": "x"}
    assert "index" not in call and call["type"] == "function"
    assert plain["usage"]["completion_tokens"] == len(SCRIPTS["forced"])
    assert plain["usage"]["prompt_tokens"] == PROMPT_SIZE + 1

    async with response:
        events = await read_remaining(response)
        assert response.headers["X-Request-ID"] != plain["id"]
        assert {event["id"] for event in events} == {response.headers["X-Request-ID"]}
    assert all(event["object"] == "chat.completion.chunk" for event in events)
    assert events[-1]["choices"] == [] and events[-1]["usage"]["prompt_tokens"] == PROMPT_SIZE
    assert all(event["usage"] is None for event in events[:-1])
    choices = [event["choices"][0] for event in events[:-1]]
    assert choices[0]["delta"] == {"role": "assistant"}
    assert all(c["finish_reason"] is None and c["index"] == 0 for c in choices[:-1])
    assert choices[-1]["finish_reason"] == "tool_calls"
    ids, arguments = {}, [[], []]
    for item in choices[1:-1]:
        delta, = item["delta"]["tool_calls"]
        index = delta["index"]
        if "id" in delta:
            assert index not in ids and delta["type"] == "function"
            assert delta["function"]["name"] == "lookup_fixture"
            ids[index] = delta["id"]
        assert index in ids
        arguments[index].append(delta["function"]["arguments"])
    assert len({call["id"], *ids.values()}) == 3 and len(arguments[1]) > 2
    assert [json.loads("".join(parts))["record"] for parts in arguments] == ["x", LONG]

    result = {"role": "tool", "tool_call_id": call["id"], "content": "S7"}
    history = [*first["messages"], message, result]
    answer = await get_json(client, "POST", CHAT, json={"messages": history, "tools": [TOOL]})
    assert answer["choices"][0]["message"]["content"] == SCRIPTS["answer"]
    result["tool_call_id"] = ids[0]
    await get_json(client, "POST", CHAT, 400, json={"messages": history, "tools": [TOOL]})


async def invalid_output(client):
    for body in (
        payload("wrong", tools=[TOOL]), payload("bad", tools=[TOOL]),
        payload("pair", tools=[TOOL], parallel_tool_calls=False),
        payload("one", tools=[TOOL], max_tokens=len(CALL)),
        payload("one", tools=[TOOL], max_tokens=len(CALL) - 2),
        payload("one", tools=[TOOL], tool_choice="none"),
    ):
        result = await get_json(client, "POST", CHAT, 422, json=body)
        assert result["error"]["type"] == "invalid_model_output", result
        async with client.post(CHAT, json={**body, **STREAM}) as response:
            assert (await read_event(response))["choices"][0]["delta"] == {"role": "assistant"}
            assert (await read_event(response))["error"]["type"] == "invalid_model_output"
            assert await read_event(response) is None


async def cancellation(client, service, fixture, disconnect):
    fixture.paused.clear()
    fixture.resume.clear()
    body = payload("pause", request_id="held", tools=[TOOL], **STREAM)
    async with client.post(CHAT, json=body) as response:
        try:
            assert (await read_event(response))["choices"][0]["delta"] == {"role": "assistant"}
            assert await asyncio.to_thread(fixture.paused.wait, 5)
            await get_json(client, "POST", CHAT, 409, json=body)
            if disconnect:
                response.close()
                while service.active:
                    await asyncio.sleep(0.001)
            else:
                await get_json(client, "DELETE", CHAT + "/held")
                assert (await read_event(response))["error"]["type"] == "request_cancelled"
                assert await read_event(response) is None
            assert not service.request_ids and service.forward_in_progress
            # Reuse the external ID while the cancelled forward still owns its pages.
            replacement = await client.post(CHAT, json=payload("short", request_id="held", **STREAM),
                                            headers={"X-Rattle-Attempt": "second"})
            await get_json(client, "DELETE", CHAT + "/held", 404)
            await get_json(client, "DELETE", CHAT + "/held", 404, headers={"X-Rattle-Attempt": "first"})
        finally:
            fixture.resume.set()
        async with replacement:
            chunks = await read_remaining(replacement)
            text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks[:-1])
            assert text == SCRIPTS["short"], chunks
        await get_json(client, "DELETE", CHAT + "/held", 404)


async def exercise(binary):
    fixture = Fixture()
    args = argparse.Namespace(
        binary=binary, model="fixture", served_model_name=None, ignore_eos=False, chat=True,
        num_pages=PAGES, page_size=WIDTH, batch_size=4, chunk_size=8,
    )
    backend = fixture.forward, fixture, PAGES * WIDTH
    driver = nullcontext() if binary else patch.object(http_server, "Driver", ScriptDriver)
    app = http_server.application(args)
    with patch.object(http_server, "load_backend", return_value=backend), driver:
        async with TestClient(TestServer(app)) as client:
            service = app[http_server.SERVICE]
            await checks(client, service)
            await tools(client)
            await invalid_output(client)
            for disconnect in (False, True):
                await asyncio.wait_for(cancellation(client, service, fixture, disconnect), 10)
            assert service.cancelled_requests == 2 and not service.failed
            assert not service.active and not service.request_ids and not service.forward_in_progress
            if binary:
                pool = service.driver.stats()
                assert not any(pool[k] for k in ("active", "waiting", "committed", "pinned")), pool
                assert pool["hits"] > 0 and pool["cached"] + pool["free"] == PAGES, pool
                assert service.driver.flush() and service.driver.stats()["free"] == PAGES
            print(json.dumps({
                "scheduler": "rattle" if binary else "fixture", "generation": "scripted",
                "finished": service.finished_requests, "cancelled": service.cancelled_requests,
                "max_batch_rows": service.max_batch_rows,
            }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", help="checked Rattle executable")
    asyncio.run(exercise(parser.parse_args().binary))
