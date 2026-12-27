"""Exercise Rattle chat with the stock OpenAI Agents SDK over loopback."""

import argparse
import asyncio
import json
import os
import re
from secrets import randbelow

from agents import Agent, ModelSettings, OpenAIProvider, RunConfig, Runner
from agents import function_tool, set_tracing_disabled
import httpx2
from openai import AsyncOpenAI


CHAT = "/v1/chat/completions"
TOOL = "lookup_fixture"
RECORD = "blue"
ARGUMENTS = {"record": RECORD}
QUESTION = "Look up record blue using lookup_fixture."


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


async def idle_metrics(http, base_url):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10
    while True:
        response = await http.get(f"{base_url}/metrics", timeout=5)
        response.raise_for_status()
        stats = response.json()
        driver = stats["driver"]
        if (
            stats["active_requests"] == 0
            and not stats["forward_in_progress"]
            and all(driver[key] == 0 for key in ("active", "waiting", "pinned", "committed"))
        ):
            return stats
        require(loop.time() < deadline, f"scheduler did not return to idle: {stats}")
        await asyncio.sleep(0.05)


def check_exchange(requests, responses, stream, value, *, native=False):
    require(len(requests) == len(responses) == 2, "expected two Chat Completions turns")
    first, second = requests
    require(all(body.get("stream", False) == stream for body in requests), "wrong transport mode")
    if native:
        require(all(body.get("tool_choice", "auto") == "auto"
                    and body["tools"][0]["function"]["strict"] is False
                    and body.get("max_completion_tokens", body.get("max_tokens")) == 128
                    for body in requests), "expected native auto-choice settings")
    else:
        require(first.get("tool_choice") == {"type": "function", "function": {"name": TOOL}},
                "the SDK did not request the fixture tool on turn one")
    require(second.get("tool_choice", "auto") == "auto", "the SDK did not reset tool choice")
    require(value not in json.dumps(first), "the fixture value leaked into the first request")

    calls = [item for item in responses[0].output if item.type == "function_call"]
    require(len(calls) == 1, "the first model response did not contain exactly one function call")
    call = calls[0]
    require(call.name == TOOL and json.loads(call.arguments) == ARGUMENTS,
            f"unexpected model call: {call.name} {call.arguments}")
    require(bool(call.call_id), "the model call had no call ID")
    require(all(item.type != "function_call" for item in responses[1].output),
            "the model called another tool after receiving the result")

    previous = first["messages"]
    history = second["messages"]
    require(history[:len(previous)] == previous, "the SDK changed the original conversation")
    new_messages = history[len(previous):]
    require([message["role"] for message in new_messages] == ["assistant", "tool"],
            "the second request did not append the assistant call and tool result")
    assistant, result = new_messages
    sent_calls = assistant.get("tool_calls", [])
    require(len(sent_calls) == 1, "incorrect number of assistant calls in the second request")
    sent_call = sent_calls[0]
    require(sent_call["id"] == result["tool_call_id"] == call.call_id,
            "the follow-up call ID did not match the model's tool call")
    require(sent_call["function"]["name"] == TOOL
            and json.loads(sent_call["function"]["arguments"]) == ARGUMENTS,
            "the SDK changed the tool call in the follow-up")
    require(result["content"] == value, "the SDK did not send the fixture output to the model")
    require(all(response.usage.input_tokens > 0 and response.usage.output_tokens > 0
                for response in responses), "missing token usage for one or both model turns")
    return call.call_id


async def exercise(config, model, stream, requests, *, probe=None):
    native = probe is not None
    value = str(10_000 + randbelow(90_000))
    executions = []

    @function_tool(failure_error_function=None, strict_mode=not native)
    def lookup_fixture(record: str) -> str:
        """Return the numeric code for a fixed fixture record.

        Args:
            record: The fixture name, always blue.
        """
        require(record == RECORD and not executions, f"unexpected fixture lookup: {record!r}")
        if probe is not None:
            probe.authorize(stream, TOOL, ARGUMENTS)
        executions.append(record)
        return value

    question = QUESTION
    instructions = (
        "Answer with the numeric result of lookup_fixture. When a tool response is "
        "available, reply with its number alone. Do not make another call."
    )
    settings = dict(max_tokens=192, parallel_tool_calls=False, tool_choice=TOOL)
    if native:
        # The native renderer uses the unmodified Qwen3 template and no call prefill.
        instructions = (
            "First call lookup_fixture exactly once to fetch the requested record. "
            "After the tool responds, reply with its number alone. Do not call it again."
        )
        question = "Use lookup_fixture to get the numeric code for the record named blue. /no_think"
        settings = dict(max_tokens=128, tool_choice="auto")
    agent = Agent(
        name="Fixture lookup",
        instructions=instructions,
        model=model,
        tools=[lookup_fixture],
        model_settings=ModelSettings(
            temperature=0, store=False, include_usage=stream, **settings,
        ),
    )
    arguments = []
    text = []
    if stream:
        result = Runner.run_streamed(agent, question, max_turns=2, run_config=config)
        async for event in result.stream_events():
            if event.type != "raw_response_event":
                continue
            if event.data.type == "response.function_call_arguments.delta" and event.data.delta:
                arguments.append(event.data.delta)
            if event.data.type == "response.output_text.delta" and event.data.delta:
                text.append(event.data.delta)
        require(arguments and json.loads("".join(arguments)) == ARGUMENTS,
                "the streamed argument deltas did not reconstruct the fixture request")
        require(value in "".join(text), "the text deltas did not contain the fixture result")
    else:
        result = await Runner.run(agent, question, max_turns=2, run_config=config)

    call_id = check_exchange(requests, result.raw_responses, stream, value, native=native)
    require(executions == [RECORD], f"expected one fixture execution, got {executions}")
    require(isinstance(result.final_output, str)
            and re.search(rf"(?<!\d){value}(?!\d)", result.final_output) is not None,
            f"the model did not use fixture output {value!r}: {result.final_output!r}")
    return {
        "model": model,
        "mode": "stream" if stream else "json",
        "tool": TOOL,
        "call_id": call_id,
        "tool_executions": len(executions),
        "tool_result": value,
        "final_output": result.final_output,
        "model_turns": len(result.raw_responses),
        "usage": [
            {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
            for response in result.raw_responses
        ],
        **({"stream_events": {"arguments": len(arguments), "text": len(text)}} if stream else {}),
    }


async def smoke(port, model, mode, host_port=None, spec=False):
    base_url = f"http://127.0.0.1:{port}"
    requests = []
    routes = {("GET", "/metrics", host_port or port), ("POST", CHAT, port)}
    hooks = {}
    if host_port:
        from tests.native_wire import Probe

        probe = Probe(host_port, spec)
        hooks["response"] = [probe.observe]

    async def capture(request):
        url = request.url
        require((url.scheme, url.host) == ("http", "127.0.0.1")
                and (request.method, url.path, url.port or 80) in routes, "unexpected network request")
        if request.method == "POST":
            requests.append(json.loads(await request.aread()))

    async with httpx2.AsyncClient(
        trust_env=False, follow_redirects=False, timeout=300, event_hooks={"request": [capture], **hooks},
    ) as http, AsyncOpenAI(
        base_url=f"{base_url}/v1", api_key="local-fixture", max_retries=0, http_client=http,
    ) as client:
        config = RunConfig(
            model_provider=OpenAIProvider(openai_client=client, use_responses=False),
            tracing_disabled=True,
        )
        modes = ("json", "stream") if mode == "both" else (mode,)
        for transport in modes:
            requests.clear()
            if host_port:
                before = await probe.idle(http)
                evidence = await exercise(config, model, transport == "stream", requests, probe=probe)
                after = await probe.idle(http)
                evidence.update(probe.verify(before, after, evidence))
                print(json.dumps(evidence), flush=True)
                continue
            before = await idle_metrics(http, base_url)
            evidence = await exercise(config, model, transport == "stream", requests)
            after = await idle_metrics(http, base_url)
            counters = ("submitted_requests", "finished_requests", "cancelled_requests")
            delta = {key: after[key] - before[key] for key in counters}
            if "execution" in after:
                require(after["execution"]["mode"] == "spec", "unexpected execution adapter")
                key = "rounds"
                delta[key] = after["execution"]["stats"][key] - before["execution"]["stats"].get(key, 0)
            else:
                key = "forward_batches"
                delta[key] = after[key] - before[key]
            require(delta["submitted_requests"] == delta["finished_requests"] == 2
                    and delta["cancelled_requests"] == 0 and delta[key] > 0,
                    f"unexpected scheduler counter changes: {delta}")
            evidence["scheduler_delta"] = delta
            evidence["idle"] = {key: after[key] for key in ("active_requests", "forward_in_progress")}
            evidence["idle"].update({key: after["driver"][key]
                                     for key in ("active", "waiting", "pinned", "committed")})
            print(json.dumps(evidence), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host-port", type=int, help="native Rattle metrics port, with Rust chat on --port")
    parser.add_argument("--native-spec", action="store_true", help="require speculative proposals on the token host")
    parser.add_argument("--model", default="Qwen3-0.6B", help="exact served model name")
    parser.add_argument("--mode", choices=("both", "json", "stream"), default="both")
    args = parser.parse_args()
    if not 1 <= args.port <= 65_535:
        parser.error("--port must be between 1 and 65535")
    if args.host_port is not None and (not 1 <= args.host_port <= 65_535 or args.host_port == args.port):
        parser.error("--host-port must be a distinct port between 1 and 65535")
    if args.native_spec and not args.host_port:
        parser.error("--native-spec requires --host-port")
    for name in tuple(os.environ):
        if name.startswith("OPENAI_"):
            del os.environ[name]
    set_tracing_disabled(True)
    asyncio.run(smoke(args.port, args.model, args.mode, args.host_port, args.native_spec))


if __name__ == "__main__":
    main()
