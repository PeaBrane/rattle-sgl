"""Real pipes and process lifetime, with scripted agent and provider ends."""
from contextlib import contextmanager
from pathlib import Path
from subprocess import Popen
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from demo.space import gateway
from demo.space.chat import StopSignal


class Gateway(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.bridge = self.root / "bridge"
        self.body = dict(id="private", session="session", messages=[dict(role="user", content="hello")],
                         max_tokens=384)
        self.events = []
        self.stop = StopSignal()
        self.drained = False
        self.failure = None
        self.children = []

        @contextmanager
        def provider(lane, tokenizer, stop, observe, *, abort):
            self.assertFalse(abort.is_set())
            try:
                for frame in self.frames:
                    observe(frame)
                yield SimpleNamespace(key="local-key", base_url="http://127.0.0.1:1/v1", closed=abort)
            finally:
                self.assertTrue(abort.is_set())
                self.drained = True
                if self.failure:
                    raise self.failure

        def spawn(argv, **kwargs):
            self.assertEqual(argv, [self.bridge, self.root / "tools.sock"])
            self.assertEqual(kwargs["env"], {})
            child = Popen(argv, **kwargs)
            self.children.append(child)
            return child

        self.enterContext(patch.object(gateway, "Provider", provider))
        self.enterContext(patch.object(gateway.subprocess, "Popen", spawn))
        self.frames = []

    def invoke(self, script, cancel_after=None):
        self.bridge.write_text(f"#!{sys.executable} -I\n" + """
import json, sys
request = json.loads(sys.stdin.buffer.readline())
assert request["key"] == "local-key" and request["model"] == "fixture"
assert request["base_url"] == "http://127.0.0.1:1/v1" and "id" not in request

def send(kind, **fields):
    print(json.dumps(dict(type=kind, **fields)), flush=True)
""" + script)
        self.bridge.chmod(0o700)

        def emit(frame):
            self.events.append(frame)
            if frame["type"] == "done":
                self.assertTrue(self.drained)
                self.assertFalse(self.stop.set())
            elif frame.get("text") == cancel_after and cancel_after is not None:
                self.assertTrue(self.stop.set())

        gateway.run(None, None, self.body, self.stop, emit, (self.bridge, self.root / "controller"),
                    self.root / "tools.sock", "fixture", abort=Event())

    def measurements(self, sequence):
        self.frames.append(dict(type="start", stats={"active": 1}, prompt_tokens=5, cached_tokens=0))
        for i, (text, reasoning, thinking) in enumerate(sequence, 1):
            meta = dict(text_length=len(text), reasoning_length=len(reasoning), completion_tokens=i)
            if thinking is not None:
                meta["thinking"] = thinking
            self.frames.append(dict(type="update", rate=i * 3, stats={"active": 1}, **meta))
        self.frames.append(dict(type="done", reason="time", stats={"active": 0}, prompt_tokens=5,
                                cached_tokens=0, **meta))

    def test_large_private_request_joins_utf8_and_batched_deltas_with_token_stats(self):
        self.body.update(tool="search_document", document="x" * 131072, thinking="low",
                         key="untrusted", base_url="bad", model="bad")
        self.frames.extend(dict(type="search", phase=p) for p in ("planning", "searching", "sources"))
        sequence = [("", "", True), ("", "例", True), ("", "例", False),
                    ("A", "例", False), ("AB", "例", False)]
        self.measurements(sequence)
        self.invoke("""
assert request['document'] == 'x' * 131072
send("reasoning", delta="例")
send("reasoning_done")
send("delta", delta="AB")
send("done", reason="length")
""")
        self.assertEqual(self.events[:4], self.frames[:4])
        updates = self.events[4:-1]
        self.assertEqual([(e["text"], e["reasoning"], e["thinking"]) for e in updates], sequence)
        self.assertEqual([e["completion_tokens"] for e in updates], [1, 2, 3, 4, 5])
        self.assertEqual([e["rate"] for e in updates], [3, 6, 9, 12, 15])
        self.assertEqual(self.events[-1]["reason"], "time")
        self.assertEqual(self.events[-1]["stats"], {"active": 0})
        self.assertNotIn("local-key", str(self.events))

    def test_stop_signals_eof_fences_late_frames_and_waits_for_drain(self):
        self.measurements([("A", "", None), ("AB", "", None)])
        self.invoke("""
send("delta", delta="A")
assert sys.stdin.buffer.read() == b""
send("delta", delta="B")
send("done", reason="stop")
""", cancel_after="A")
        self.assertEqual([e["type"] for e in self.events], ["start", "update", "done"])
        self.assertEqual(self.events[-1]["reason"], "cancelled")
        self.assertEqual(self.events[-1]["text"], "A")
        self.assertEqual(self.events[-1]["completion_tokens"], 1)
        self.assertEqual(self.children[0].returncode, 0)

    def test_worker_exception_wins_over_private_bridge_error(self):
        self.failure = PermissionError("quota")
        with self.assertRaisesRegex(PermissionError, "quota"):
            self.invoke('send("error", message=request["key"])')
        self.assertEqual(self.events, [])

    def test_time_cutoff_before_first_answer_is_not_an_empty_success(self):
        self.body["thinking"] = "low"
        self.measurements([("", "idea", True)])
        with self.assertRaisesRegex(gateway.InvalidTurn, "GPU time ran out"):
            self.invoke('send("reasoning", delta="idea")\nsend("error", message=request["key"])')
        self.assertNotIn("done", [e["type"] for e in self.events])

    def test_pinned_bridge_empty_answer_requires_an_empty_provider_receipt(self):
        self.body["thinking"] = "low"
        self.measurements([("", "idea", True), ("", "idea", False)])
        self.frames[-1]["reason"] = "stop"
        script = """
send("reasoning", delta="idea")
send("reasoning_done")
send("error", message="Model request failed. Please try again.")
"""
        with self.assertRaisesRegex(gateway.InvalidTurn, "no answer"):
            self.invoke(script)
        self.frames[-1]["text_length"] = 1
        self.stop = StopSignal()
        with self.assertRaisesRegex(RuntimeError, "Agent failed"):
            self.invoke(script)

    def test_malformed_incomplete_or_duplicate_terminal_is_not_public_success(self):
        for response in ('send("error", message=request["key"])', 'print("x" * 65537)',
                         'send("done", reason="stop")', 'send("delta", delta="A")',
                         'send("done", reason="stop")\nsend("done", reason="stop")'):
            with self.subTest(response=response):
                self.stop = StopSignal()
                self.events.clear()
                self.frames.clear()
                self.measurements([("A", "", None)])
                with self.assertRaises(RuntimeError) as caught:
                    self.invoke(response)
                self.assertNotIn("local-key", str(caught.exception))
                self.assertNotIn("done", [e["type"] for e in self.events])
                self.assertIsNotNone(self.children[-1].returncode)

    def test_timeout_reaps_child_and_next_turn_is_fresh(self):
        with patch.object(gateway, "TIMEOUT", 0.15), self.assertRaises(TimeoutError):
            self.invoke("sys.stdin.buffer.read()")
        self.assertIsNotNone(self.children[0].returncode)
        self.assertTrue(self.drained)
        self.assertFalse(self.stop.is_set())
        self.stop, self.drained = StopSignal(), False
        self.measurements([("new", "", None)])
        self.invoke('send("delta", delta="new")\nsend("done", reason="length")')
        self.assertEqual(self.events[-1]["text"], "new")
        self.assertEqual(len(self.children), 2)
