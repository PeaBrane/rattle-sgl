"""Replay the CLI and its Rattle controller against a gated loopback SSE provider."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Condition, Event, Thread
import unittest


WAIT = 10
MODEL = "loopback-fixture"


@dataclass
class Exchange:
    path: str
    request: dict
    frames: Queue = field(default_factory=Queue)
    closed: Event = field(default_factory=Event)

    def delta(self, finish=None, **delta):
        event = {
            "id": "chatcmpl-fixture", "object": "chat.completion.chunk", "created": 1,
            "model": MODEL, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        self.frames.put(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode())

    def tool(self, index, arguments, call_id=None):
        function = {"arguments": arguments}
        call = {"index": index, "function": function}
        if call_id is not None:
            call.update(id=call_id, type="function")
            function["name"] = "calculator"
        self.delta(tool_calls=[call])

    def finish(self, reason="stop"):
        self.delta(finish=reason)
        self.frames.put(b"data: [DONE]\n\n")
        self.frames.put(None)


class SSEHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        self.connection.settimeout(WAIT)
        length = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(length))
        exchange = Exchange(self.path, request)
        self.server.exchanges.append(exchange)
        self.server.requests.put(exchange)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            while (frame := exchange.frames.get(timeout=2 * WAIT)) is not None:
                self.wfile.write(frame)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # Cancelling a stream may close the client socket before the late write.
        finally:
            exchange.closed.set()


class Provider(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), SSEHandler)
        self.requests = Queue()
        self.exchanges = []
        self.base_url = f"http://127.0.0.1:{self.server_port}/v1"

    def __enter__(self):
        self.thread = Thread(target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.shutdown()
        for exchange in self.exchanges:
            exchange.frames.put(None)
            exchange.closed.wait(WAIT)
        self.server_close()
        self.thread.join(WAIT)


class Agent:
    def __init__(self, process):
        self.process = process
        self.condition = Condition()
        self.output = bytearray()
        self.status = []
        self.next_status = 0
        self.readers = [Thread(target=self.read_output), Thread(target=self.read_status)]
        for reader in self.readers:
            reader.start()

    def read_output(self):
        while chunk := self.process.stdout.read1(4096):
            with self.condition:
                self.output.extend(chunk)
                self.condition.notify_all()

    def read_status(self):
        for line in self.process.stderr:
            with self.condition:
                self.status.append(line.decode(errors="replace").strip())
                self.condition.notify_all()

    def send(self, line):
        self.process.stdin.write(f"{line}\n".encode())
        self.process.stdin.flush()

    def wait_status(self, status):
        with self.condition:
            if not self.condition.wait_for(lambda: status in self.status[self.next_status:], WAIT):
                raise AssertionError(f"missing {status!r} after {self.next_status}: {self.status}")
            self.next_status = self.status.index(status, self.next_status) + 1

    def wait_output(self, value):
        with self.condition:
            if not self.condition.wait_for(lambda: value.encode() in self.output, WAIT):
                raise AssertionError(f"missing streamed {value!r}: {bytes(self.output)!r}, {self.status}")

    def wait_exit(self):
        code = self.process.wait(timeout=WAIT)
        for reader in self.readers:
            reader.join(WAIT)
            if reader.is_alive():
                raise AssertionError("agent left an output pipe open")
        if code != 0:
            raise AssertionError(f"agent exited with {code}: {self.status}")

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=WAIT)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=WAIT)
        self.process.stdin.close()
        for reader in self.readers:
            reader.join(WAIT)
        self.process.stdout.close()
        self.process.stderr.close()


def dialogue(request):
    return [(message["role"], message.get("content")) for message in request["messages"]
            if message["role"] != "system"]


class Replay(unittest.TestCase):
    @contextmanager
    def run_agent(self, provider, *options):
        with TemporaryDirectory() as directory:
            wrapper = Path(directory) / "controller"
            pid_file = wrapper.with_suffix(".pid")
            wrapper.write_text(
                f"#!/bin/sh\nprintf '%s\\n' \"$$\" >> {shlex.quote(str(pid_file))}\n"
                f"exec {shlex.quote(str(self.controller))} \"$@\"\n"
            )
            wrapper.chmod(0o700)
            env = {name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL") if name in os.environ}
            command = [self.binary, "--controller", wrapper, "--base-url", provider.base_url,
                       "--model", MODEL, *options]
            agent = Agent(subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=subprocess.PIPE, env=env))
            try:
                yield agent
                agent.wait_exit()
                pids = [int(line) for line in pid_file.read_text().splitlines()]
                self.assertTrue(pids, "no Rattle controller executed")
                for pid in pids:
                    with self.assertRaises(ProcessLookupError, msg=f"controller still running: {pid}"):
                        os.kill(pid, 0)
                self.assertTrue(provider.requests.empty(), "unexpected extra model request")
            finally:
                agent.close()

    def request(self, provider, *, tools=False):
        try:
            exchange = provider.requests.get(timeout=WAIT)
        except Empty:
            self.fail("missing OpenAI streaming request")
        self.assertEqual(exchange.path, "/v1/chat/completions")
        self.assertEqual(exchange.request["model"], MODEL)
        self.assertIs(exchange.request["stream"], True)
        if tools:
            names = [tool["function"]["name"] for tool in exchange.request["tools"]]
            self.assertIn("calculator", names)
            self.assertEqual(exchange.request["tool_choice"], "auto")
        else:
            self.assertFalse(exchange.request.get("tools"))
        return exchange

    def tool_results(self, request, ids):
        messages = request["messages"]
        assistant, *results = messages[-len(ids) - 1:]
        self.assertEqual(assistant["role"], "assistant")
        self.assertEqual([call["id"] for call in assistant["tool_calls"]], ids)
        self.assertEqual([message["role"] for message in results], ["tool"] * len(ids))
        self.assertEqual([message["tool_call_id"] for message in results], ids)
        return [message["content"] for message in results]

    def assert_terminals(self, agent, *expected):
        terminals = [status for status in agent.status
                     if status in ("done", "stopped") or status.startswith("error ")]
        self.assertEqual(terminals, list(expected))

    def test_parallel_tools_partial_failure_and_bounded_followup(self):
        with (
            Provider() as provider,
            self.run_agent(provider, "--prompt", "calculate two sums", "--max-tokens", "64") as agent,
        ):
            plan = self.request(provider, tools=True)
            self.assertEqual(dialogue(plan.request), [("user", "calculate two sums")])
            plan.delta(role="assistant")
            plan.tool(0, '{"op":"add","a":', "call_sum")
            plan.tool(1, '{"op":"add","a":9223372036854775807,', "call_overflow")
            plan.tool(1, '"b":1}')
            plan.tool(0, '2,"b":5}')
            plan.finish("tool_calls")

            followup = self.request(provider, tools=True)
            good, bad = self.tool_results(followup.request, ["call_sum", "call_overflow"])
            self.assertEqual(good, "7")
            self.assertIn("overflow", json.loads(bad)["error"])
            followup.tool(0, '{"op":"multiply","a":6,"b":7}', "call_product")
            followup.finish("tool_calls")

            answer = self.request(provider)
            self.assertEqual(answer.request["max_tokens"], 64)
            product, = self.tool_results(answer.request, ["call_product"])
            self.assertEqual(product, "42")
            answer.delta(content="The valid results are 7 and 42.")
            answer.finish()
            agent.wait_status("done")
        self.assertIn("tool 0 ok", agent.status)
        self.assertIn("tool 1 failed", agent.status)
        self.assertEqual(agent.output.decode().splitlines(), ["The valid results are 7 and 42."])
        self.assert_terminals(agent, "done")

    def test_steer_while_streaming_preserves_queued_turn(self):
        with Provider() as provider, self.run_agent(provider, "--no-tools") as agent:
            agent.wait_status("ready")
            agent.send("original request")
            stale = self.request(provider)
            stale.delta(content="visible before steer")
            agent.wait_status("answering")
            agent.wait_output("visible before steer")

            agent.send("queued request")
            agent.wait_status("queued")
            agent.send("/steer use the corrected input")
            agent.wait_status("steer accepted")
            agent.wait_status("steer applied")
            replacement = self.request(provider)
            corrected, = dialogue(replacement.request)
            self.assertEqual(corrected[0], "user")
            self.assertIn("original request", corrected[1])
            self.assertIn("use the corrected input", corrected[1])
            stale.delta(content="STALE after steering")
            stale.finish()
            self.assertTrue(stale.closed.wait(WAIT), "old stream remained open after steering")
            replacement.delta(reasoning_content="synthetic reasoning")
            replacement.delta(rattle_reasoning_done=True)
            replacement.delta(content="corrected answer")
            replacement.finish()
            agent.wait_status("done")

            queued = self.request(provider)
            self.assertEqual(dialogue(queued.request), [corrected, ("assistant", "corrected answer"),
                                                        ("user", "queued request")])
            queued.delta(content="queued answer")
            queued.finish()
            agent.wait_status("done")
            agent.send("/quit")
        self.assertNotIn(b"STALE", agent.output)
        self.assertNotIn(b"synthetic reasoning", agent.output)
        self.assert_terminals(agent, "done", "done")
        self.assertEqual(agent.status.count("steer applied"), 1)
        for text in (b"visible before steer", b"corrected answer", b"queued answer"):
            self.assertEqual(agent.output.count(text), 1)

    def test_duplicate_and_unfinished_tool_calls_never_dispatch(self):
        with Provider() as provider, self.run_agent(provider) as agent:
            agent.wait_status("ready")
            agent.send("duplicate tool IDs")
            duplicate = self.request(provider, tools=True)
            duplicate.tool(0, '{"op":"add","a":1,"b":2}', "repeated")
            duplicate.tool(1, '{"op":"add","a":3,"b":4}', "repeated")
            duplicate.finish("tool_calls")
            agent.wait_status("error provider")

            agent.send("disconnect before DONE")
            unfinished = self.request(provider, tools=True)
            unfinished.tool(0, '{"op":"add","a":5,"b":6}', "not_committed")
            unfinished.delta(finish="tool_calls")
            unfinished.frames.put(None)
            agent.wait_status("error provider")

            agent.send("recover cleanly")
            recovery = self.request(provider, tools=True)
            self.assertEqual(dialogue(recovery.request), [("user", "recover cleanly")])
            recovery.finish()
            answer = self.request(provider)
            answer.delta(content="clean answer")
            answer.finish()
            agent.wait_status("done")
            agent.send("/quit")
        self.assertFalse(any(status.startswith("tool ") for status in agent.status))
        self.assertEqual(agent.output.count(b"clean answer"), 1)
        self.assert_terminals(agent, "error provider", "error provider", "done")

    def test_stop_and_malformed_stream_leave_clean_history(self):
        with Provider() as provider, self.run_agent(provider, "--no-tools") as agent:
            agent.wait_status("ready")
            agent.send("cancel this")
            stopped = self.request(provider)
            stopped.delta(content="visible before Stop")
            agent.wait_output("visible before Stop")
            agent.send("/stop")
            agent.wait_status("stopped")
            stopped.delta(content="STALE after Stop")
            stopped.finish()
            self.assertTrue(stopped.closed.wait(WAIT), "old stream remained open after Stop")

            agent.send("send malformed SSE")
            malformed = self.request(provider)
            self.assertEqual(dialogue(malformed.request), [("user", "send malformed SSE")])
            malformed.frames.put(b"data: invalid json\n\n")
            malformed.finish()
            agent.wait_status("error provider")

            agent.send("recover")
            recovery = self.request(provider)
            self.assertEqual(dialogue(recovery.request), [("user", "recover")])
            recovery.delta(content="recovered")
            recovery.finish()
            agent.wait_status("done")
            agent.send("/quit")
        self.assertNotIn(b"STALE", agent.output)
        self.assertEqual(agent.output.count(b"recovered"), 1)
        self.assert_terminals(agent, "stopped", "error provider", "done")

    def test_stalled_stream_hits_deadline_and_releases_turn(self):
        with Provider() as provider, self.run_agent(provider, "--no-tools", "--timeout-ms", "1500") as agent:
            agent.wait_status("ready")
            agent.send("stall this request")
            stalled = self.request(provider)
            agent.wait_status("error timeout")
            stalled.delta(content="STALE after timeout")
            stalled.finish()
            self.assertTrue(stalled.closed.wait(WAIT), "old stream remained open after deadline")

            agent.send("after deadline")
            recovery = self.request(provider)
            self.assertEqual(dialogue(recovery.request), [("user", "after deadline")])
            recovery.delta(content="deadline recovery")
            recovery.finish()
            agent.wait_status("done")
            agent.send("/quit")
        self.assertNotIn(b"STALE", agent.output)
        self.assert_terminals(agent, "error timeout", "done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path, help="built rattle-agent CLI")
    parser.add_argument("--controller", required=True, type=Path, help="built Rattle controller")
    args, unittest_args = parser.parse_known_args()
    Replay.binary = args.binary.resolve(strict=True)
    Replay.controller = args.controller.resolve(strict=True)
    unittest.main(argv=[sys.argv[0], *unittest_args])
