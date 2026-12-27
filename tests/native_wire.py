"""Observe both SDK turns without consuming or reassembling the SDK's stream."""
import asyncio
import json

import httpx2


IDLE = ("active", "waiting", "pinned", "committed", "inflight")


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key in SDK exchange")
    return obj


def decode_json(raw):
    return json.loads(raw, object_pairs_hook=_unique_object)


class Capture(httpx2.AsyncByteStream):
    def __init__(self, stream):
        self.stream = stream
        self.data = bytearray()

    async def __aiter__(self):
        async for chunk in self.stream:
            if len(self.data) + len(chunk) > 256 * 1024:
                raise RuntimeError("oversized fixture response")
            self.data.extend(chunk)
            yield chunk

    async def aclose(self):
        await self.stream.aclose()


def decode(data, stream):
    if not stream:
        return [decode_json(data)]
    lines = [line[5:].strip() for line in data.splitlines() if line.startswith(b"data:")]
    if not lines or lines.pop() != b"[DONE]":
        raise RuntimeError("incomplete SSE response")
    return [decode_json(line) for line in lines]


def check_turn(frames, reason, usage, call_id):
    if not frames or any("error" in f for f in frames):
        raise RuntimeError("empty or failed chat stream")
    ids = {f["id"] for f in frames}
    choices = [c for f in frames for c in f["choices"]]
    endings = [i for i, c in enumerate(choices) if c.get("finish_reason") is not None]
    if (len(ids) != 1 or not next(iter(ids)) or endings != [len(choices) - 1]
            or choices[-1]["finish_reason"] != reason):
        raise RuntimeError(f"invalid request ID or termination, expected {reason}")
    calls = [tc for c in choices for tc in (c.get("delta", c.get("message")).get("tool_calls") or [])]
    if call_id is None:
        if calls:
            raise RuntimeError("unexpected call on answer turn")
    elif (not calls or calls[0].get("id") != call_id or any(tc.get("id") for tc in calls[1:])
          or any(tc.get("index", 0) != 0 for tc in calls)):
        raise RuntimeError("inconsistent tool identity")
    counts = [(f["usage"]["prompt_tokens"], f["usage"]["completion_tokens"])
              for f in frames if f.get("usage")]
    if usage is not None and counts != [(usage["input_tokens"], usage["output_tokens"])]:
        raise RuntimeError("wire usage does not match the SDK")
    return {"id": ids.pop(), "finish_reason": reason, "frames": len(frames),
            "tool_fragments": len(calls)}


class Probe:
    def __init__(self, port, spec):
        self.url = f"http://127.0.0.1:{port}/metrics"
        self.spec = spec
        self.responses = []

    async def observe(self, response):
        if response.request.method == "POST":
            response.stream = Capture(response.stream)
            self.responses.append(response.stream)

    def authorize(self, stream, name, arguments):
        first, = self.responses
        frames = decode(first.data, stream)
        parts = [part for frame in frames for c in frame["choices"]
                 for part in (c.get("delta", c.get("message")).get("tool_calls") or [])]
        if not parts or not parts[0].get("id"):
            raise RuntimeError("no call ID on the wire")
        check_turn(frames, "tool_calls", None, parts[0]["id"])
        names = [part["function"]["name"] for part in parts if part["function"].get("name")]
        raw = "".join(part["function"].get("arguments") or "" for part in parts)
        if names != [name] or decode_json(raw) != arguments:
            raise RuntimeError("wire call does not match the permitted fixture")

    async def idle(self, http):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10
        while True:
            response = await http.get(self.url, timeout=5)
            response.raise_for_status()
            stats = response.json()
            if all(stats[key] == 0 for key in IDLE):
                return stats
            if loop.time() >= deadline:
                raise RuntimeError(f"Rattle host did not settle: {stats}")
            await asyncio.sleep(0.05)

    def verify(self, before, after, evidence):
        call, answer = self.responses
        stream = evidence["mode"] == "stream"
        wire = [
            check_turn(decode(call.data, stream), "tool_calls", evidence["usage"][0], evidence["call_id"]),
            check_turn(decode(answer.data, stream), "stop", evidence["usage"][1], None),
        ]
        self.responses.clear()
        if wire[0]["id"] == wire[1]["id"]:
            raise RuntimeError("request ID reused across SDK turns")
        delta = {k: after[k] - before[k] for k in ("terminals", "cancelled", "stale", "hits")}
        if delta["terminals"] != 2 or delta["cancelled"] or delta["stale"] or not delta["hits"]:
            raise RuntimeError(f"unexpected host counters: {delta}")
        if self.spec:
            for key in ("spec_rounds", "spec_proposed", "spec_accepted", "spec_rescrubs"):
                delta[key] = after[key] - before.get(key, 0)
            if not (0 < delta["spec_rounds"] <= delta["spec_proposed"]
                    and 0 <= delta["spec_accepted"] <= delta["spec_proposed"]):
                raise RuntimeError(f"expected speculative verification: {delta}")
        elif any(k.startswith("spec_") for k in after):
            raise RuntimeError("unexpected speculative execution")
        return {"frontend": "rust-hermes", "host": "--serve-spec" if self.spec else "--serve",
                "wire": wire, "scheduler_delta": delta, "idle": {key: after[key] for key in IDLE}}
