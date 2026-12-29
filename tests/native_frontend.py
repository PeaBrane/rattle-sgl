"""Exercise the actual Dynamo Rust frontend, checked Rattle host and a held device."""

import argparse
from contextlib import closing, contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from tests import reactor


def fixture(directory, tools=False):
    model = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
        "normalizer": None, "post_processor": None,
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": r"[\s\S]"},
                          "behavior": "Isolated", "invert": False},
        "decoder": {"type": "Fuse"},
        "model": {"type": "WordLevel", "vocab": {chr(i): i for i in range(128)}, "unk_token": "?"},
    }
    template = (
        "{% for m in messages %}"
        "{% for call in m.tool_calls %}call={{ call.id }}:{{ call.function.name }}|{% endfor %}"
        "{{ m.role }}{% if m.tool_call_id %}:{{ m.tool_call_id }}{% endif %}={{ m.content }}|"
        "{% endfor %}assistant="
    )
    if tools:
        # Normal ASCII tokens keep delimiters incremental. One UTF-8 byte per
        # fallback token exercises the decoder's real pending-run logic.
        vocab = {**model["model"]["vocab"], **{f"<0x{i:02X}>": i + 128 for i in range(256)}}
        model.update(decoder={"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]},
                     model={"type": "BPE", "vocab": vocab, "merges": [], "byte_fallback": True})
        template = "{% if tools %}{{ tools[0].function.name }}|{% endif %}" + template
    (directory / "tokenizer.json").write_text(json.dumps(model))
    (directory / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))


@contextmanager
def process(*args, env=None):
    p = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, bufsize=0, env=env)
    try:
        yield p
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=5)
        p.stdout.close()


def start_client(port, **data):
    conn = HTTPConnection(reactor.HOST, port, timeout=5)
    endpoint = "/v1/chat/completions" if "messages" in data else "/v1/completions"
    payload = {"model": "mock", "temperature": 0, **data}
    conn.request("POST", endpoint, json.dumps(payload), {"Content-Type": "application/json"})
    return closing(conn)


def verify(port, host, worker):
    prompt = "prefix for cache! xyz"
    ids = list(prompt.encode())
    goal = bytes(reactor.expected_tokens(ids, 3)).decode()
    with start_client(port, prompt=prompt, max_tokens=3) as conn:
        for step in range(3):
            row, = worker.batch().values()
            if step == 0:
                assert row.start == 0 and row.tokens == ids, row
            worker.complete(row)
        with conn.getresponse() as response:
            result = json.load(response)
            assert response.status == 200, result
            assert result["choices"][0]["text"] == goal, result
            assert result["usage"]["completion_tokens"] == 3, result
    reactor.wait_metrics(host, **reactor.IDLE, terminals=1, hits=0)

    with start_client(port, prompt=ids, max_tokens=3, stream=True) as conn:
        row, = worker.batch().values()
        assert row.start == 16 and row.tokens == ids[16:], row
        worker.complete(row)
        with conn.getresponse() as response:
            events = [reactor.read_event(response)]
            for _ in range(2):
                row, = worker.batch().values()
                worker.complete(row)
                events.append(reactor.read_event(response))
            assert "".join(e["choices"][0]["text"] for e in events) == goal, events
            assert reactor.read_event(response)["choices"][0]["finish_reason"] == "length"
            assert reactor.read_event(response) is None and not response.read()
    reactor.wait_metrics(host, **reactor.IDLE, terminals=2, hits=16)

    with start_client(port, prompt="disconnect", max_tokens=16, stream=True) as conn:
        first, = worker.batch().values()
        worker.complete(first)
        with conn.getresponse() as response:
            assert reactor.read_event(response)["choices"][0]["text"]
            held, = worker.batch().values()
    reactor.wait_metrics(host, inflight=1, pinned=1, cancelled=1, terminals=3)
    worker.complete(held)
    reactor.wait_metrics(host, **reactor.IDLE, cancelled=1, terminals=3)

    with start_client(port, messages=[{"role": "user", "content": "hi"}], max_tokens=1) as conn:
        row, = worker.batch().values()
        assert bytes(row.tokens) == b"user=hi|assistant=", row
        worker.complete(row)
        with conn.getresponse() as response:
            result = json.load(response)
            assert response.status == 200, result
            text = result["choices"][0]["message"]["content"]
            assert text == bytes(reactor.expected_tokens(row.tokens, 1)).decode(), result
    with start_client(port, prompt="avoid", max_tokens=1, temperature=1) as conn:
        with conn.getresponse() as response:
            assert 400 <= response.status < 500, response.status
    stats = reactor.wait_metrics(host, **reactor.IDLE, cancelled=1, terminals=4)
    print("Dynamo Rust frontend JSON, SSE, reuse, disconnect and chat passed", json.dumps(stats))


def verify_grpc(port, host, worker):
    command = ["cargo", "test", "--locked", "--manifest-path", "native/frontend/Cargo.toml",
               "openengine_abort", "--", "--ignored", "--nocapture"]
    token, = reactor.expected_tokens([65, 66], 1)
    env = {**os.environ, "RATTLE_TEST_PORT": str(port), "RATTLE_TEST_TOKEN": str(token)}
    if os.environ.get("RATTLE_TEST_RELEASE") == "1":
        command.insert(2, "--release")
    worker.link.settimeout(70)
    with process(*command, env=env) as client:
        first, = worker.batch().values()
        assert first.tokens == [65, 66], first
        worker.complete(first)
        held, = worker.batch().values()
        assert held.rid == first.rid and held.tokens == [token]
        reactor.wait_metrics(host, cancelled=2, terminals=5, pinned=1, inflight=1)
        worker.complete(held)
        successor, = worker.batch().values()
        assert successor.rid != first.rid and successor.tokens == [65, 66]
        worker.complete(successor)
        last, = worker.batch().values()
        assert last.rid == successor.rid and last.tokens == [token]
        worker.complete(last, eos=True)
        assert client.wait(timeout=5) == 0, client.stdout.read()
        stats = reactor.wait_metrics(host, **reactor.IDLE, cancelled=2, terminals=6)
        print("OpenEngine gRPC info, generate, abort and recovery passed", json.dumps(stats))


def verify_tools(port, host, worker):
    tool = {"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"q": {"type": "string"}}}}}
    call = '<tool_call>{"name":"f","arguments":{"q":"雪"}}</tool_call>'.encode()

    def turn(data, end="stop", *, stream=True):
        limit = len(data) if end == "length" else 128
        assert 0 < len(data) <= limit and (end == "length" or len(data) < limit)
        with start_client(port, messages=[{"role": "user", "content": "go"}],
                          tools=[tool], max_tokens=limit, stream=stream) as conn:
            previous = None
            for byte in data:
                row, = worker.batch().values()
                if previous is None:
                    prompt = b"f|user=go|assistant="
                    assert bytes(row.tokens) == prompt[row.start:], row
                else:
                    assert row.tokens == [previous]
                previous = byte if byte < 128 else byte + 128
                worker.reply(row, previous)
            if end != "length":
                held, = worker.batch().values()
                if end == "cancel":
                    assert reactor.request_json(host, "DELETE", f"/generate/{held.rid}") == {"cancelled": True}
                    reactor.wait_metrics(host, cancelled=3, pinned=len(held.pages), inflight=1)
                else:
                    worker.reply(held, eos=True)
            with conn.getresponse() as response:
                assert response.status == 200, response.status
                if not stream:
                    return json.load(response)["choices"][0]
                events = []
                while (event := reactor.read_event(response)) is not None:
                    events.append(event)
                assert events and not response.read()
            if end == "cancel":
                assert "error" in events.pop(), events
                assert all(e["choices"][0].get("finish_reason") is None for e in events)
                worker.reply(held, eos=True)
            assert len({e["id"] for e in events}) == 1
            return [e["choices"][0] for e in events]

    def deltas(choices, key):
        return "".join(c["delta"].get(key) or "" for c in choices)

    def fragments(choices):
        return [part for c in choices for part in (c["delta"].get("tool_calls") or [])]

    prefix = "<think>雪</think>ok".encode()
    cancelled = turn(prefix + call + b"\xe9", "cancel")
    assert deltas(cancelled, "reasoning_content") == "雪" and deltas(cancelled, "content") == "ok", cancelled
    assert not fragments(cancelled), cancelled
    reactor.wait_metrics(host, **reactor.IDLE, cancelled=3, terminals=7)

    valid = turn(prefix + call)
    assert deltas(valid, "reasoning_content") == "雪" and deltas(valid, "content") == "ok", valid
    assert valid[-1]["finish_reason"] == "tool_calls", valid
    parts = fragments(valid)
    assert len(parts) > 1 and parts[0]["id"] and parts[0]["function"]["name"] == "f", parts
    assert all(p["index"] == 0 for p in parts) and not any(p.get("id") for p in parts[1:])
    assert "".join(p["function"].get("arguments") or "" for p in parts) == '{"q":"雪"}'
    limited = turn(call, "length")
    assert limited[-1]["finish_reason"] == "length" and not fragments(limited), limited

    # A valid first call must stay private even if the parser drops or repairs the second.
    for second in (
        b"<tool_call>{",
        b'<tool_call>{"name":"f"}</tool_call>',
        b'<tool_call>{"name":"f","arguments":{"q":"a","q":"b"}}</tool_call>',
    ):
        data = call + b"\n" + second
        invalid = turn(data, stream=False)
        assert invalid["finish_reason"] != "tool_calls" and not invalid["message"].get("tool_calls"), invalid
        events = turn(data)
        assert not fragments(events) and all(c.get("finish_reason") != "tool_calls" for c in events), events

    data = call + b'\n<tool_call>{"name":"f","arguments":{"q":"sun"}}</tool_call>'
    expected = ('{"q":"雪"}', '{"q":"sun"}')
    pair = turn(data, stream=False)
    a, b = pair["message"]["tool_calls"]
    assert pair["finish_reason"] == "tool_calls" and a["id"] and b["id"] and a["id"] != b["id"], pair
    for item, raw in zip((a, b), expected, strict=True):
        assert item["function"] == {"name": "f", "arguments": raw}, item

    streamed = turn(data)
    assert [c.get("finish_reason") for c in streamed if c.get("finish_reason")] == ["tool_calls"], streamed
    parts = fragments(streamed)
    assert {part["index"] for part in parts} == {0, 1}, parts
    ids = set()
    for index, raw in enumerate(expected):
        group = [part for part in parts if part["index"] == index]
        assert group[0]["id"] and group[0]["function"]["name"] == "f", group
        assert all(not p.get("id") and not p["function"].get("name") for p in group[1:]), group
        assert "".join(p["function"].get("arguments") or "" for p in group) == raw, group
        ids.add(group[0]["id"])
    assert len(ids) == 2, parts
    tail = turn("雪".encode())
    assert deltas(tail, "content") == "雪" and not fragments(tail), tail
    stats = reactor.wait_metrics(host, **reactor.IDLE, cancelled=3, terminals=18)
    print("Hermes tool and reasoning publication, UTF-8, cancellation and recovery passed", json.dumps(stats))


@contextmanager
def stack(binary, frontend, tools=False):
    with TemporaryDirectory() as tmp, socket.socket() as listener:
        fixture(Path(tmp), tools)
        listener.bind((reactor.HOST, 0))
        listener.listen(1)
        listener.settimeout(10)
        with process(binary, "--serve", "0", str(listener.getsockname()[1])) as engine:
            link, _ = listener.accept()
            with link, link.makefile("rb") as reader:
                link.settimeout(8)
                worker = reactor.Worker(link, reader)
                host = reactor.listen_port(engine.stdout)
                with socket.socket() as reservation:
                    reservation.bind((reactor.HOST, 0))
                    port = reservation.getsockname()[1]
                flags = ["--qwen3-tools"] if tools else []
                with process(frontend, str(host), str(port), "mock", tmp, *flags) as server:
                    deadline = monotonic() + 10
                    while True:
                        try:
                            with closing(HTTPConnection(reactor.HOST, port, timeout=2)) as conn:
                                conn.request("GET", "/v1/models")
                                with conn.getresponse() as response:
                                    assert response.status == 200, response.read()
                                    assert json.load(response)["data"][0]["id"] == "mock"
                            break
                        except ConnectionRefusedError:
                            assert server.poll() is None and monotonic() < deadline
                            sleep(0.05)
                    assert reactor.request_json(port, "GET", "/ready") == {"status": "ready"}
                    yield port, host, worker
                    assert server.poll() is None
                    reactor.request_json(host, "POST", "/drain", status=202)
                    assert engine.wait(timeout=5) == 0
                    assert reactor.request_json(port, "GET", "/ready", status=503) == {"status": "not_ready"}


def run(binary, frontend, tools=False):
    with stack(binary, frontend, tools) as (port, host, worker):
        verify(port, host, worker)
        verify_grpc(port, host, worker)
        if tools:
            verify_tools(port, host, worker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--frontend", required=True, type=Path)
    parser.add_argument("--qwen3-tools", action="store_true")
    args = parser.parse_args()
    run(args.binary.resolve(), args.frontend.resolve(), args.qwen3_tools)
