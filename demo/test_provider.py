"""Exercise the private inference process boundary over real loopback sockets."""
from contextlib import closing, redirect_stderr
from contextvars import ContextVar
from http.client import HTTPConnection
from io import StringIO
import json
from pathlib import Path
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from runtime import chat, provider, webtool
from demo.test_webtool import BINARY, Tokenizer, request


VISITOR = ContextVar("visitor")


def post(server, key=None, **fields):
    body = dict(model="mock", stream=True, messages=request()["messages"], max_tokens=128)
    body.update(fields)
    with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as conn:
        headers = {"Authorization": "Bearer " + (server.key if key is None else key)}
        conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
        with conn.getresponse() as response:
            return response.status, response.read()


def choices(data):
    *rows, done = data.decode().strip().split("\n\n")
    if done != "data: [DONE]":
        raise AssertionError("Incomplete stream")
    return [json.loads(row.removeprefix("data: "))["choices"][0] for row in rows]


def answer_messages(calls, *results):
    assistant = dict(role="assistant", content=None, tool_calls=calls)
    rows = [dict(role="tool", tool_call_id=call["id"], content=json.dumps(result))
            for call, result in zip(calls, results, strict=True)]
    return [*request()["messages"], assistant, *rows]


class Endpoint(TestCase):
    def test_reserved_reasoning_markers_are_withheld_across_every_split(self):
        for reply in ("ok<think>hidden</think>tail", "ok</think>tail",
                      "ok< THINK >hidden< / think>tail", "ok<think mode='on'>hidden</think>tail",
                      "ok<think>hidden<think>inner</think>hidden</think>tail"):
            for split in range(1, len(reply)):
                pieces = [reply[:split], reply[split:]]
                turn = chat.Completion(lambda ids: "".join(pieces[i] for i in ids), 2, "off")
                turn.append(0)
                self.assertTrue("oktail".startswith(turn.fields["text"]), (reply, split))
                turn.append(1)
                self.assertEqual(turn.fields["text"], "oktail")
        for literal in ("2 < 3", "<thread>", "<thinker>", "<", "x </", "x < t"):
            turn = chat.Completion(lambda ids: "".join(map(chr, ids)), 32, "off")
            for char in literal:
                turn.append(ord(char))
            turn.finish()
            self.assertEqual(turn.fields["text"], literal)

    def test_per_turn_capability_no_logs_and_bounded_input(self):
        log, lane = StringIO(), Mock()
        with provider.Provider(lane, Tokenizer(), chat.StopSignal(), None) as previous:
            key = previous.key
        with redirect_stderr(log), provider.Provider(lane, Tokenizer(), chat.StopSignal(), None) as server:
            self.assertEqual(server.base_url, f"http://127.0.0.1:{server.server_port}/v1")
            self.assertEqual(post(server, key=key)[0], 401)
            self.assertEqual(post(server, key="")[0], 401)
            self.assertEqual(post(server, stream=False)[0], 400)
            # The server must reject this length before reading the body.
            # Writing the full rejected body can reset the connection on Linux.
            with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as conn:
                headers = {"Authorization": "Bearer " + server.key, "Content-Length": "131073"}
                conn.request("POST", "/v1/chat/completions", headers=headers)
                with conn.getresponse() as response:
                    self.assertEqual(response.status, 413)
        self.assertEqual(log.getvalue(), "")
        lane.generate.assert_not_called()
        self.assertFalse(server.thread.is_alive())
        self.assertEqual(server.fileno(), -1)

    def test_worker_failure_propagates_privately_without_cancelling_visitor(self):
        stop = chat.StopSignal()
        lane = Mock(kv_bytes=None)
        failure = RuntimeError("private quota error")
        lane.generate.side_effect = failure
        with self.assertRaises(RuntimeError) as ex:
            with provider.Provider(lane, Tokenizer(), stop, None) as server:
                _, data = post(server)
                self.assertNotIn(b"private", data)
                self.assertNotIn(b"[DONE]", data)
                self.assertIn(b'"error"', data)
                raise ValueError("downstream error")
        self.assertIs(ex.exception, failure)
        self.assertFalse(stop.is_set())


@skipUnless(BINARY, "Set RATTLE_CHAT_TEST_BINARY to a scheduler executable")
class Inference(TestCase):
    def setUp(self):
        self.stop = chat.StopSignal()
        self.tokenizer = Tokenizer()
        self.frames, self.prompts, self.replies = [], [], []
        self.grants = self.closed = 0
        self.lane = chat.Lane(Path(BINARY), self.worker, lambda ids: "".join(map(chr, ids)), {0}, None)
        self.addCleanup(self.lane.reset)
        self.addCleanup(VISITOR.reset, VISITOR.set("original visitor"))

    def server(self):
        return provider.Provider(self.lane, self.tokenizer, self.stop, self.frames.append)

    def worker(self, filename, first):
        self.grants += 1
        try:
            yield from webtool.cold_batches(self.forward, first)
        finally:
            self.assertEqual(VISITOR.get(), "original visitor")
            self.closed += 1

    def forward(self, row):
        self.assertEqual(VISITOR.get(), "original visitor")
        self.prompts.append(self.tokenizer.text[tuple(row[2])])
        for token in map(ord, self.replies.pop(0)):
            if (yield token) is None:
                return
        yield 0

    def test_auto_parallel_results_one_grant_metadata_only(self):
        self.replies = ['["calculate","4+6"],["weather","Paris"]]', "private thought</think>10 🧮"]
        with self.server() as server, patch.object(webtool.calculate, "evaluate") as evaluate:
            VISITOR.set("different visitor")
            plan = choices(post(server, rattle_phase="plan", rattle_tool="auto")[1])
            evaluate.assert_not_called()
            self.assertEqual(plan[-1]["finish_reason"], "tool_calls")
            self.assertIsNone(self.lane.proc)
            self.assertEqual(self.closed, 0)
            calls = plan[1]["delta"]["tool_calls"]
            self.assertEqual([c["index"] for c in calls], [0, 1])
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"query": "4+6"})
            messages = answer_messages(calls, ["Calculator", [{"snippet": "10"}], []], None)
            rows = choices(post(server, messages=messages, rattle_tool="auto", thinking="low")[1])
            self.assertEqual(post(server)[0], 409)
        self.assertEqual((self.grants, self.closed), (1, 1))
        self.assertIsNone(self.lane.proc)
        self.assertNotIn("Previous private", self.prompts[0])
        self.assertIn("Previous private", self.prompts[1])
        self.assertIn("No result available", self.prompts[1])
        self.assertEqual(rows[-1]["finish_reason"], "stop")
        deltas = [row["delta"] for row in rows]
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "private thought")
        self.assertEqual(sum(bool(d.get("rattle_reasoning_done")) for d in deltas), 1)
        self.assertEqual("".join(d.get("content", "") for d in deltas), "10 🧮")
        self.assertEqual([f["phase"] for f in self.frames if "phase" in f], ["planning", "batch", "results"])
        self.assertFalse(any("text" in f or "reasoning" in f for f in self.frames))
        self.assertEqual(self.frames[-1]["text_length"], 4)
        self.assertFalse(any(self.frames[-1]["stats"].values()))
        self.assertTrue(self.stop.set(), "The public turn is still owned by the harness")

    def test_empty_auto_plan_and_length(self):
        self.replies = ["]", "abcdef"]
        with self.server() as server:
            plan = choices(post(server, rattle_phase="plan", rattle_tool="auto")[1])
            self.assertEqual(plan[-1]["finish_reason"], "stop")
            self.assertFalse(any("tool_calls" in item["delta"] for item in plan))
            rows = choices(post(server, rattle_tool="auto", max_tokens=3)[1])
        self.assertEqual([f["phase"] for f in self.frames if "phase" in f], ["planning", "direct"])
        self.assertEqual(rows[-1]["finish_reason"], "length")
        self.assertEqual("".join(row["delta"].get("content", "") for row in rows), "abc")
        self.assertEqual((self.grants, self.closed), (1, 1))

    def test_manual_binds_result_to_issued_call(self):
        self.replies = ["4+6</parameter></function></tool_call>", "10"]
        with self.assertRaisesRegex(webtool.InvalidTurn, "Mismatched tool results"):
            with self.server() as server:
                plan = choices(post(server, rattle_phase="plan", rattle_tool="calculate")[1])
                calls = plan[1]["delta"]["tool_calls"]
                messages = answer_messages(calls, ["Calculator", [{"snippet": "10"}], []])
                messages[-1]["tool_call_id"] = "stale-call"
                self.assertNotIn(b"[DONE]", post(server, messages=messages, rattle_tool="calculate")[1])
        self.assertEqual((self.grants, self.closed), (1, 1))
        self.assertEqual(len(self.prompts), 1)

    def test_valid_json_without_eos_cannot_authorize_calls(self):
        self.replies = ['["calculate","4+6"]]']
        with self.assertRaisesRegex(webtool.InvalidTurn, "cut short"):
            with self.server() as server:
                _, data = post(server, rattle_phase="plan", rattle_tool="auto", max_tokens=len(self.replies[0]))
                self.assertNotIn(b"tool_calls", data)
                self.assertNotIn(b"[DONE]", data)
        self.assertIsNone(self.lane.proc)
        self.assertEqual((self.grants, self.closed), (1, 1))

    def test_stop_in_flight_suppresses_late_token_and_drains(self):
        def forward(row):
            yield ord("a")
            self.stop.set()
            yield ord("b")

        self.forward = forward
        with self.server() as server:
            _, data = post(server)
            self.assertNotIn(b"[DONE]", data)
            self.assertNotIn(b'"content": "b"', data)
        self.assertEqual(self.frames[-1]["reason"], "cancelled")
        self.assertFalse(any(self.frames[-1]["stats"].values()))
        self.assertEqual(self.closed, 1)
        self.assertIsNone(self.lane.proc)

    def test_disconnect_drains_before_next_turn_without_setting_public_stop(self):
        issued, resume, retired = Event(), Event(), Event()

        def forward(row):
            issued.set()
            self.assertTrue(resume.wait(3))
            yield ord("x")
            self.fail("Late token scheduled a successor")

        self.forward = forward
        with self.server() as server:
            def observe(frame):
                self.frames.append(frame)
                if frame["type"] == "done":
                    retired.set()

            server.emit = observe
            body = dict(model="mock", stream=True, messages=request()["messages"], max_tokens=128)
            with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=3)) as conn:
                conn.request("POST", "/v1/chat/completions", json.dumps(body),
                             {"Authorization": "Bearer " + server.key})
                with conn.getresponse():
                    self.assertTrue(issued.wait(2))
            resume.set()
            self.assertTrue(retired.wait(2))
        self.assertFalse(self.stop.is_set())
        self.assertEqual(self.frames[-1]["reason"], "cancelled")
        self.assertFalse(any(self.frames[-1]["stats"].values()))
        self.assertIsNone(self.lane.proc)
        self.assertEqual(self.closed, 1)

        del self.forward
        self.replies = ["fresh"]
        with self.server() as replacement:
            self.assertEqual(post(replacement, key=server.key)[0], 401)
            rows = choices(post(replacement)[1])
        self.assertEqual("".join(r["delta"].get("content", "") for r in rows), "fresh")
        self.assertFalse(any("rattle_reasoning_done" in r["delta"] for r in rows))
        self.assertEqual(self.frames[-1]["reason"], "stop")
        self.assertEqual((self.grants, self.closed), (2, 2))
