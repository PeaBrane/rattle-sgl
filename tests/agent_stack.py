"""Run two real tool clients through the native frontend and host on CPU."""

import argparse
import json
import re
import sys

from tests import agent_client, reactor
from tests.native_frontend import process, stack


class Script:
    """Recover the rendered ASCII prompt from the pages the host actually selected."""

    def __init__(self, worker):
        self.worker = worker
        self.pages = [bytearray(worker.width) for _ in range(worker.pages)]

    def receive(self):
        row, = self.worker.batch().values()
        for pos, token in enumerate(row.tokens, row.start):
            page, offset = divmod(pos, self.worker.width)
            self.pages[row.pages[page]][offset] = token
        return row

    def turn(self, respond):
        row = self.receive()
        rid = row.rid
        while True:
            assert row.rid == rid
            end = row.start + len(row.tokens)
            prompt = b"".join(self.pages[i] for i in row.pages)[:end].decode("ascii")
            if prompt.endswith("|assistant="):
                break
            self.worker.reply(row)
            row = self.receive()

        text = respond(prompt)
        assert 0 < len(text) < 128
        for token in text.encode("ascii"):
            self.worker.reply(row, token)
            row = self.receive()
            assert row.rid == rid and row.start == end and row.tokens == [token], row
            end += 1
        self.worker.reply(row, eos=True)
        return prompt


def call(history, name, arguments):
    def respond(prompt):
        assert prompt == f"{name}|{history}assistant=", prompt
        body = json.dumps({"name": name, "arguments": arguments}, separators=(",", ":"))
        return f"<tool_call>{body}</tool_call>"
    return respond


def result(prompt, history, name):
    assert prompt.startswith(history), prompt
    match = re.fullmatch(rf"call=([^|:]+):{name}\|assistant=[^|]*\|tool:\1=(\d+)\|assistant=",
                         prompt[len(history):])
    assert match, prompt
    return match[2]


def cli(port, host, script, agent, controller):
    question = "What is 37 times 61? Use the calculator."
    history = f"user={question}|"
    with process(agent, "--controller", controller, "--base-url", f"http://{reactor.HOST}:{port}/v1",
                 "--model", "mock", "--plan-tokens", "128", "--max-tokens", "128",
                 "--prompt", question) as client:
        script.turn(call(history, "calculator", {"op": "multiply", "a": 37, "b": 61}))
        plan = script.turn(lambda _: "no further calls")
        answer = script.turn(lambda prompt: result(prompt, history, "calculator"))
        assert plan == "calculator|" + answer, (plan, answer)
        output, _ = client.communicate(timeout=10)
        assert client.returncode == 0 and output == b"2257\n", output
    stats = reactor.wait_metrics(host, **reactor.IDLE, terminals=3, cancelled=0, stale=0)
    assert stats["hits"] > 0, stats
    print("CLI calculator round trip and prefix reuse passed", flush=True)


def sdk(port, host, script):
    history = f"system={agent_client.INSTRUCTIONS}|user={agent_client.QUESTION}|"
    name = agent_client.TOOL
    with process(sys.executable, "-B", "-m", "tests.agent_client", "--port", str(port),
                 "--host-port", str(host), "--model", "mock") as client:
        for _ in range(2):  # The stock SDK client runs JSON and streaming in order.
            script.turn(call(history, name, agent_client.ARGUMENTS))
            script.turn(lambda prompt: result(prompt, f"{name}|{history}", name))
        output, _ = client.communicate(timeout=10)
        assert client.returncode == 0, output
        assert [json.loads(line)["mode"] for line in output.splitlines()] == ["json", "stream"]
        print(output.decode(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--frontend", required=True)
    parser.add_argument("--agent", required=True)
    parser.add_argument("--controller", required=True)
    args = parser.parse_args()
    with stack(args.binary, args.frontend, tools=True) as (port, host, worker):
        script = Script(worker)
        cli(port, host, script, args.agent, args.controller)
        sdk(port, host, script)
