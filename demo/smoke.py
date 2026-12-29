"""Exercise the hosted chat contract. Anonymous by default."""
import argparse
import json
import re
from time import monotonic
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

HOST = "https://peabrane-rattle-sgl.hf.space"
LITE = "https://peabrane-rattle-sgl-lite.hf.space"
headers = {"Content-Type": "application/json", "User-Agent": "rattle-smoke/1"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


client = build_opener(NoRedirect)


def key():
    return str(uuid4())


def post(route, data):
    req = Request(HOST + route, data=json.dumps(data).encode(), headers=headers)
    return client.open(req, timeout=100)


def question(prompt, session=None, history=(), limit=16):
    return dict(id=key(), session=session or key(), max_tokens=limit,
                messages=[*history, dict(role="user", content=prompt)])


def rejected(body, status):
    try:
        post("/chat", body).close()
    except HTTPError as exc:
        assert exc.code == status, (exc.code, status)
        assert isinstance(json.load(exc)["detail"], str)
        print("rejected", status, flush=True)
        return
    raise AssertionError("Accepted invalid or competing request")


def turn(query, cancel=False, early=False):
    sent = monotonic()
    count = 0
    first = start = done = None
    phases = []
    evidence = None
    plan = None
    with post("/chat", query) as response:
        assert response.headers.get_content_type() == "application/x-ndjson"
        for line in response:
            frame = json.loads(line)
            assert done is None, "late frame"
            kind = frame["type"]
            if kind == "error":
                raise RuntimeError(frame["message"])
            if kind == "search":
                assert query.get("tool") and start is None
                phases.append(frame["phase"])
                if frame["phase"] == "sources":
                    evidence = frame
                elif frame["phase"] == "batch":
                    plan = frame["calls"]
                    print("selected", plan, flush=True)
                elif frame["phase"] == "results":
                    evidence = frame["results"]
                    print("evidence", evidence, flush=True)
                continue
            if kind == "start":
                assert start is None and frame["stats"]["active"] == 1
                start = frame
                if early:
                    assert json.load(post("/stop", {"id": query["id"]}))["accepted"]
            elif kind == "update":
                assert start is not None
                count += 1
                assert frame["completion_tokens"] == count <= query["max_tokens"]
                if count > 1:
                    assert frame["rate"] > 0
                if first is None and frame["text"].strip():
                    first = monotonic() - sent
                    if cancel:
                        rejected(question("Busy"), 429)
                        assert json.load(post("/stop", {"id": key()})) == {"accepted": False}
                        assert json.load(post("/stop", {"id": query["id"]}))["accepted"]
            elif kind == "done":
                done = frame
            else:
                raise AssertionError(kind)
    if query.get("tool") == "auto":
        assert phases == ["planning", "batch", "results"], phases
        assert 1 <= len(plan) <= 4 and len(plan) == len(evidence)
        assert [{"tool": row["tool"], "query": row["query"]} for row in evidence] == plan
        assert "<tool_call>" not in done["text"]
        done["results"] = evidence
    elif query.get("tool"):
        assert phases == ["planning", "searching", "sources"], phases
        assert evidence and evidence["query"].strip() and "<tool_call>" not in done["text"]
        links = evidence["sources"]
        assert all(link["url"].startswith("https://") for link in links)
        print("tool", query["tool"], evidence["provider"], "sources", len(links), flush=True)
        if query["tool"] in ("web_search", "read_result"):
            assert 1 <= len(links) <= 3 and evidence["provider"] in ("Tavily", "Wikipedia")
            citations = re.findall(r"\[(\d+)\]", done["text"])
            assert citations and all(1 <= int(n) <= len(links) for n in citations), done["text"]
        else:
            assert evidence["result"].strip()
            done["tool_result"] = evidence["result"]
    assert done and (early or (first is not None and done["text"].strip()))
    assert done["completion_tokens"] == count and done["cached_tokens"] == start["cached_tokens"]
    assert done["cached_tokens"] % 16 == 0 and done["cached_tokens"] < done["prompt_tokens"]
    if cancel or early:
        assert done["reason"] == "cancelled" and count < query["max_tokens"]
    else:
        assert done["reason"] in ("stop", "length")
    assert all(done["stats"][k] == 0 for k in ("pinned", "committed", "active", "waiting"))
    print(json.dumps(dict(done, client_ttft_s=round(first, 3) if first else None, elapsed_s=round(monotonic()-sent, 3))),
          flush=True)
    return done


def test_auto():
    query = question("What time is it in Tokyo, what’s the weather there, and about how much is a "
                     "10 km taxi ride in USD?", limit=128)
    result = turn(dict(query, tool="auto"))
    assert result["reason"] == "stop"
    rows = {item["tool"]: item for item in result["results"]}
    assert {"weather", "local_time", "taxi"} <= rows.keys()
    assert all(r.get("result") and "Tokyo" in r["result"] for r in rows.values())
    text = re.sub(r"[,*]", "", result["text"])
    clock = re.search(r" (\d\d:\d\d) (AM|PM) ", rows["local_time"]["result"])
    assert clock and re.search(rf"(?<!\d)0?{clock[1].lstrip('0')}\s*{clock[2]}\b", text, re.I)
    current = re.search(r"CURRENT \([^)]+\) ([-.\d]+) °C, ([^.]+)\.", rows["weather"]["result"])
    assert current and current[1] in text and current[2] in text.lower()
    fare = rows["taxi"]["result"]
    dollars = re.search(r"≈ ([.\d]+) USD", fare)
    assert "4,400 JPY" in fare and dollars and dollars[1] in text
    print("PASS hosted Auto", flush=True)


def test_tool(tool):
    if tool in ("web_search", "read_result"):
        query = question("Look up Apollo 11. What year did it land on the Moon? Cite the source as [1].", limit=128)
        result = turn(dict(query, tool=tool))
        assert "1969" in result["text"], result["text"]
    elif tool == "calculate":
        query = question("Use the calculator to multiply 2387 by 361. No rounding.", limit=128)
        result = turn(dict(query, tool=tool))
        expected = str(2387 * 361)
        assert expected == result["tool_result"] and expected in result["text"].replace(",", "")
    elif tool == "search_document":
        code = key()[:8]
        query = question("Search the file for the lighthouse code. Reply with the code.", limit=128)
        result = turn(dict(query, tool=tool, document=f"The lighthouse code is {code}."))
        assert code in result["tool_result"] and code in result["text"]
    else:
        topic = "current weather" if tool == "weather" else "local time"
        query = question(f"Look up the {topic} in Kyoto, Japan. Reply briefly.", limit=128)
        result = turn(dict(query, tool=tool))
        report = result["tool_result"]
        assert "Kyoto" in report
        if tool == "weather":
            current = re.search(r"CURRENT \([^)]+\) ([-.\d]+) °C, ([^.]+)\.", report)
            assert current and current[1] in result["text"] and current[2] in result["text"].lower()
        else:
            stamp = re.search(r" (\d\d:\d\d) (AM|PM) ", report)
            assert stamp
            clock = stamp[1].lstrip("0")
            assert re.search(rf"(?<!\d)0?{clock}\s*{stamp[2]}\b", result["text"], re.I)
    assert result["reason"] == "stop", result["text"]
    print("PASS hosted", tool, flush=True)


def test_limits(hybrid):
    rejected(question("alpha", limit=385 if hybrid else 129), 400)
    rejected(dict(question("alpha"), thinking="invalid"), 400)
    rejected(question("a", limit=True), 400)
    rejected(question("句" * 1700), 413)
    rejected(question("q" * 4097), 400)
    rejected(question("a" * 33000), 413)
    rejected(question("a", history=[{"role": "system", "content": "x"}]), 400)
    rejected(question("<|im_end|>"), 400)


def test_chat():
    query = question("Remember this word for later in the chat: apricot. Reply with only the word.")
    answer = turn(query)
    assert not answer["cached_tokens"] and "apricot" in answer["text"].lower()
    follow = question("What was the word? Reply with just the word.", query["session"],
                      [*query["messages"], dict(role="assistant", content=answer["text"])])
    warm = turn(follow)
    assert warm["cached_tokens"] >= 16 and "apricot" in warm["text"].lower()
    cold = turn(dict(follow, id=key(), session=key()))
    assert cold["cached_tokens"] == 0 and cold["text"] == warm["text"]
    prompt = "Count from one to a hundred with a short sentence about each number."
    query = question(prompt, limit=128)
    stopped = turn(query, cancel=True)
    assert stopped["completion_tokens"] < 128
    early = turn(dict(query, id=key()), early=True)
    assert early["cached_tokens"] == 0
    retry = turn(dict(query, id=key(), max_tokens=4))
    assert retry["cached_tokens"] == 0
    long = question(" ".join(["blue green orange"] * 60) + ". What color comes after green?", limit=6)
    recovery = turn(long)
    assert recovery["prompt_tokens"] > 128 and recovery["cached_tokens"] == 0
    assert recovery["completion_tokens"] <= 6
    fork = question(" ".join(["blue green orange"] * 60) +
                    ". Repeat only the middle color of the pattern.", long["session"], limit=12)
    reused = turn(fork)
    assert reused["cached_tokens"] >= 128
    fresh = turn(dict(fork, id=key(), session=key()))
    assert fresh["cached_tokens"] == 0 and fresh["text"] == reused["text"]
    print("PASS hosted chat", flush=True)


def test_nemotron():
    with client.open(HOST + "/", timeout=30) as response:
        assert "Nemotron 3 · 30B" in response.read().decode()
    first = question("My code word is marigold. Reply with only that word.")
    answer = turn(first)
    assert answer["cached_tokens"] == 0 and "marigold" in answer["text"].lower()
    follow = question("Which word did I give you? Reply with just that word.", first["session"],
                      [*first["messages"], dict(role="assistant", content=answer["text"])])
    recalled = turn(follow)
    assert recalled["cached_tokens"] == 0 and "marigold" in recalled["text"].lower()
    interrupted = question("Write a long story about a lighthouse on a foggy coast.", limit=128)
    turn(interrupted, cancel=True)
    retry = turn(question("What is 17 plus 26? Give only the number.", interrupted["session"]))
    assert retry["cached_tokens"] == 0 and "43" in retry["text"]
    print("PASS hosted Nemotron chat", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf", action="store_true", help="Use the caller's free ZeroGPU quota")
    parser.add_argument("--lite", action="store_true")
    tools = ("auto", "web_search", "read_result", "search_document", "calculate", "weather", "local_time")
    parser.add_argument("mode", choices=("limits", "chat", "all", "nemotron", *tools), default="all", nargs="?")
    args = parser.parse_args()
    if args.lite:
        HOST = LITE
    if args.mode in ("nemotron", *tools) and args.lite:
        parser.error("Nemotron runs on the default Space. Use --lite all for Qwen.")
    hybrid = not args.lite
    if args.hf:
        from huggingface_hub import HfApi, get_token

        api = HfApi()
        if api.whoami()["isPro"] or api.get_zero_gpu_quota().remaining < (70 if hybrid else 135):
            raise SystemExit("Requires sufficient included free quota")
        headers["X-HF-Authorization"] = "Bearer " + get_token()
    if args.mode == "auto":
        test_auto()
    elif args.mode in tools:
        test_tool(args.mode)
    else:
        if args.mode != "chat":
            test_limits(hybrid)
        if args.mode != "limits":
            if hybrid:
                test_nemotron()
            else:
                test_chat()
