"""Replay the staged Space with native agent, controller and scheduler binaries.

Set RATTLE_{SPACE,AGENT,CHAT}_TEST_BINARY respectively. The hosted SDK and
model are doubles. The optional RATTLE_NEMOTRON_TEMPLATE exercises pinned Jinja.
"""
import asyncio
from contextlib import chdir, contextmanager, redirect_stdout
from contextvars import ContextVar
from importlib import import_module
from io import StringIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import Mock, patch
from uuid import uuid4

from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import HTMLResponse

from demo.publish import release
from demo.test_webtool import CALL, QUERY, Tokenizer, request


BINARIES = [os.environ.get(f"RATTLE_{name}_TEST_BINARY") for name in ("SPACE", "AGENT", "CHAT")]
WAIT = 8


class Tokens(Tokenizer):
    def encode(self, text, **kwargs):
        if text == "</think>":
            return [13]
        return super().encode(text, **kwargs)

    def decode(self, ids, **_):
        return "".join("</think>" if token == 13 else chr(token) for token in ids)


def post(body, path="/chat"):
    content = json.dumps(body, ensure_ascii=False).encode()
    chunks = [content[:41], content[41:]]

    async def receive():
        return dict(type="http.request", body=chunks.pop(0), more_body=bool(chunks))

    return Request(dict(type="http", method="POST", path=path,
                        headers=[(b"content-type", b"application/json")]), receive)


class Visitor:
    def __init__(self):
        self.current = ContextVar("visitor")

    def get(self):
        return self.current.get()

    @contextmanager
    def set_context_var(self, turn):
        token = self.current.set(turn)
        try:
            yield
        finally:
            self.current.reset(token)


def hosted_modules(visitor, tokenizer, binaries):
    zero = SimpleNamespace(
        zerogpu_mode_enabled=lambda: True, context=visitor, ZeroGPUMiddleware=object,
        ZeroGPUQuotaExceeded=type("Quota", (Exception,), {}),
        ZeroGPUPendingCreditsExceeded=type("Pending", (Exception,), {}),
    )
    engine = SimpleNamespace(model_name="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
                             revision="stub", tokenizer=tokenizer, eos={0}, kv_bytes=None)
    server = Mock()
    server.get.return_value = server.post.return_value = lambda handler: handler
    return {
        "artifacts": SimpleNamespace(install_agent=lambda _: binaries),
        "spaces": SimpleNamespace(zero=zero, GPU=lambda **_: lambda worker: worker),
        "spaces.zero": zero,
        "gradio": SimpleNamespace(Server=Mock(return_value=server)),
        "fastapi": SimpleNamespace(HTTPException=HTTPException, Request=Request),
        "fastapi.responses": SimpleNamespace(HTMLResponse=HTMLResponse),
        "device": SimpleNamespace(executor=lambda _: None),
        "runtime.engine": SimpleNamespace(Engine=Mock(return_value=engine)),
        "uvicorn": SimpleNamespace(),
    }


@skipUnless(all(BINARIES), "set all three RATTLE_{SPACE,AGENT,CHAT}_TEST_BINARY paths")
class SpaceAgent(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bridge, controller, self.scheduler = [Path(name).resolve(strict=True) for name in BINARIES]
        self.tokenizer = Tokens()
        self.visitor = Visitor()
        modules = hosted_modules(self.visitor, self.tokenizer, (self.bridge, controller))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.object(tempfile, "tempdir", "/tmp"))  # Short AF_UNIX paths on macOS.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(sys.modules, modules))
        for name, data in release(True).items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(data)
            if name.endswith(".py") and name[:-3] not in modules:
                sys.modules.pop(name[:-3], None)
        self.enterContext(patch.object(sys, "path", [str(root), *sys.path]))
        self.chat = import_module("runtime.chat")
        self.enterContext(patch.object(import_module("hosting"), "install", return_value=self.scheduler))
        with chdir(root), redirect_stdout(StringIO()):
            self.app = import_module("app")
        self.assertTrue(self.app.HYBRID)
        self.app.ENGINE.steps = lambda _, row: self.app.webtool.cold_batches(self.forward, row)
        self.app.gpu_steps = Mock(wraps=self.app.gpu_steps)
        self.prompts, self.replies, self.owners, self.closed = [], [], [], []
        self.wire, self.children, self.retired, self.cancelled = [], [], {}, []
        self.endpoints, self.servers = [], set()
        self.block = self.force_close = None
        self.pending, self.resume = Event(), Event()
        self.observe()
        self.addCleanup(self.check_shutdown)
        await self.enterAsyncContext(self.app.lifespan(self.app.app))
        self.helper = self.children.pop()[1]
        self.addCleanup(self.resume.set)

    def check_shutdown(self):
        self.assertFalse(Path(self.app.TOOLS).exists())
        if hasattr(self, "helper"):
            self.assertIsNotNone(self.helper.poll())

    def observe(self):
        provider = self.app.gateway.Provider
        handler = import_module("runtime.provider").Handler
        complete, spawn, rpc = provider.complete, subprocess.Popen, self.app.lane.rpc
        receive = handler.do_POST

        def trace(peer):
            self.endpoints.append((peer.client_address[0], peer.path))
            self.servers.add(peer.server)
            return receive(peer)

        def record(server, body, *args, **kwargs):
            self.wire.append(body)
            return complete(server, body, *args, **kwargs)

        def child(argv, **kwargs):
            self.assertEqual(kwargs.get("env"), {})
            proc = spawn(argv, **kwargs)
            self.children.append((Path(argv[0]), proc))
            return proc

        def receipt(command):
            result = rpc(command)
            if command == "M":
                self.retired[self.app.lane.serial] = dict(zip(self.chat.FIELDS, result, strict=True))
            if command.startswith("D ") and result == [3]:
                self.cancelled.append(command)
            return result

        self.enterContext(patch.object(provider, "complete", record))
        self.enterContext(patch.object(handler, "do_POST", trace))
        self.enterContext(patch.object(subprocess, "Popen", child))
        self.app.lane.rpc = receipt

    def forward(self, row):
        owner = self.visitor.get()
        self.owners.append(owner.identity)
        start, _, tokens = row
        self.assertEqual(start, 0)
        self.assertEqual(len(self.prompts), len(self.closed))
        prompt = self.tokenizer.text[tuple(tokens)]
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if callable(reply):
            reply = reply(prompt)
        try:
            for index, char in enumerate(reply):
                if index == self.block:
                    self.pending.set()
                    self.assertTrue(self.resume.wait(WAIT))
                    self.assertTrue(owner.disconnect_detector())
                row = yield ord(char)
                if row is None:
                    return
                self.assertEqual(row[2], [13 if index == self.force_close else ord(char)])
            yield 0
        finally:
            self.closed.append(owner.identity)

    async def begin(self, *replies, owner="first", tool=None, thinking="off"):
        self.replies = list(replies)
        body = dict(request(), thinking=thinking, max_tokens=384)
        body["messages"][-1]["content"] = "Calculate 77 × 53."
        if tool:
            body["tool"] = tool
        else:
            del body["tool"]
        self.body = body
        with self.visitor.set_context_var(SimpleNamespace(identity=owner, disconnected=lambda: False)):
            return await self.app.chat(post(body))

    def released(self):
        self.assertFalse(self.app.running)
        self.assertIsNone(self.app.lane.proc)
        self.assertEqual(self.closed, self.owners)
        self.assertFalse(self.replies)
        self.assertEqual(len(self.retired), len(self.prompts))
        for stats in self.retired.values():
            self.assertFalse(any(stats[key] for key in self.chat.RELEASE_FIELDS), stats)
        for _, proc in self.children:
            self.assertIsNotNone(proc.poll())
        self.assertEqual(self.endpoints, [("127.0.0.1", "/v1/chat/completions")] * len(self.wire))
        for server in self.servers:
            self.assertFalse(server.thread.is_alive())
            self.assertEqual(server.socket.fileno(), -1)

    async def finish(self, response, expected="stop"):
        async with asyncio.timeout(WAIT):
            frames = [json.loads(raw) async for raw in response.body_iterator]
        self.released()
        self.assertEqual([f["type"] for f in frames if f["type"] in ("done", "error")],
                         ["error" if expected == "error" else "done"], frames[-1:])
        if expected != "error":
            self.assertEqual(frames[-1]["reason"], expected)
        return frames

    async def test_calculator_result_crosses_http_and_thinking_is_separate(self):
        prefix = self.app.webtool.call_prefix("calculate")
        plan = CALL.replace("web_search", "calculate").replace(QUERY, "77 * 53").removeprefix(prefix)

        def answer(prompt):
            self.assertIn("4081", prompt)
            return "count</think>4081"

        frames = await self.finish(await self.begin(plan, answer, tool="calculate", thinking="low"))
        self.assertEqual([binary for binary, _ in self.children].count(self.bridge), 1)
        self.assertEqual([binary for binary, _ in self.children].count(self.scheduler), 2)
        self.assertEqual(self.app.gpu_steps.call_count, 1)
        self.assertEqual(self.owners, ["first", "first"])
        self.assertEqual([row["rattle_phase"] for row in self.wire], ["plan", "answer"])
        self.assertTrue(all(row["stream"] for row in self.wire))
        self.assertNotIn("Previous private", self.prompts[0])
        self.assertTrue(self.prompts[0].endswith(prefix))
        self.assertIn("Previous private", self.prompts[1])
        call, result = self.wire[-1]["messages"][-2:]
        self.assertEqual(result["role"], "tool")
        self.assertEqual(result["tool_call_id"], call["tool_calls"][0]["id"])
        self.assertIn("4081", result["content"])
        self.assertEqual(frames[-1]["text"], "4081")
        self.assertEqual(frames[-1]["reasoning"], "count")
        self.assertEqual(frames[-1]["reasoning_end"], "natural")
        self.assertTrue(any(f.get("thinking") and f.get("reasoning") for f in frames))
        self.assertTrue(any(f.get("text") == "40" for f in frames))
        self.assertTrue(all("4081".startswith(f.get("text", "")) for f in frames))
        self.assertEqual([f.get("result") for f in frames if f.get("phase") == "sources"], ["4081"])

    async def test_auto_none_keeps_history_private_then_rebinds_visitor(self):
        frames = await self.finish(await self.begin("]", "Direct", tool="auto"))
        self.assertEqual([f["phase"] for f in frames if "phase" in f], ["planning", "direct"])
        self.assertFalse(any(f.get("thinking") or f.get("reasoning") for f in frames))
        self.assertNotIn("Previous private", self.prompts[0])
        self.assertIn("Previous private", self.prompts[1])
        self.assertEqual(frames[-1]["text"], "Direct")
        frames = await self.finish(await self.begin("New", owner="second"))
        self.assertEqual(self.owners, ["first", "first", "second"])
        self.assertEqual(self.app.gpu_steps.call_count, 2)
        self.assertEqual(frames[-1]["text"], "New")

    @contextmanager
    def stalled_tools(self):
        stalled = str(Path(self.app.ROOT.name) / "stalled.sock")
        with socket.socket(socket.AF_UNIX) as listener, patch.object(self.app, "TOOLS", stalled):
            listener.bind(stalled)
            listener.listen(1)
            listener.setblocking(False)
            yield listener

    async def test_invalid_plan_fails_before_tools_or_answer(self):
        plan = '["calculate","77 * 53"],["shell","invalid"]]'
        with self.stalled_tools() as listener:
            frames = await self.finish(await self.begin(plan, tool="auto"), "error")
            with self.assertRaises(BlockingIOError):
                listener.accept()
        self.assertEqual([row["rattle_phase"] for row in self.wire], ["plan"])
        self.assertFalse(any(f.get("phase") in ("searching", "batch", "results") for f in frames))
        self.assertNotIn("shell", json.dumps(frames))

    async def test_auto_batch_keeps_calculations_in_call_order(self):
        plan = '["calculate","77 * 53"],["calculate","53 + 77"]]'
        frames = await self.finish(await self.begin(plan, "4081, 130", tool="auto"))
        results, = [f["results"] for f in frames if f.get("phase") == "results"]
        self.assertEqual([row["result"] for row in results], ["4081", "130"])
        call, first, second = self.wire[-1]["messages"][-3:]
        ids = [f["id"] for f in call["tool_calls"]]
        self.assertEqual(len(set(ids)), 2)
        self.assertEqual([first["tool_call_id"], second["tool_call_id"]], ids)
        self.assertIn("4081", first["content"])
        self.assertIn("130", second["content"])

    async def test_forced_reasoning_close_preserves_answer_budget(self):
        self.force_close = self.chat.THINKING["high"]
        thought, answer = "x" * self.force_close, "π" * 384
        response = await self.begin(thought + "!" + answer, thinking="high")
        frames = await self.finish(response, "length")
        self.assertEqual(frames[-1]["reasoning"], thought)
        self.assertEqual(frames[-1]["reasoning_end"], "budget")
        self.assertEqual(frames[-1]["text"], answer)
        self.assertEqual(frames[-1]["completion_tokens"], len(thought) + 1 + len(answer))
        self.assertFalse(any(f.get("text") and f.get("thinking") for f in frames))

    async def test_low_prefers_a_late_line_break_without_truncating_the_answer(self):
        thought = "short.\n" + "x" * 34 + "\n"
        self.force_close = len(thought)
        frames = await self.finish(await self.begin(thought + "!answer", thinking="low"))
        self.assertEqual(frames[-1]["reasoning"], thought.strip())
        self.assertEqual(frames[-1]["reasoning_end"], "budget")
        self.assertEqual(frames[-1]["text"], "answer")

    async def test_reopened_reasoning_is_private_on_direct_auto_and_tool_turns(self):
        for tool, plan, level, before in [(None, [], "off", ""), ("auto", ["]"], "off", "ok"),
                                          ("calculate", ["77*53</parameter></function></tool_call>"],
                                           "low", "first</think>ok")]:
            with self.subTest(tool=tool):
                response = await self.begin(*plan, before + "<think>hidden<THINK>nested</think>"
                                            "still hidden< / THINK >tail</think>",
                                            tool=tool, thinking=level)
                frames = await self.finish(response)
                expected = "oktail" if before else "tail"
                self.assertEqual(frames[-1]["text"], expected)
                self.assertTrue(all(expected.startswith(f.get("text", "")) for f in frames))
                self.assertNotIn("hidden", str(frames))
                self.assertNotIn("nested", str(frames))

    async def test_auto_low_forced_close_then_wrapped_answer_and_late_close(self):
        self.force_close = 48
        plan = '["calculate","77 * 53"]]'
        reply = ("x" * 48 + "!unconfirmed notes\n<response>40<think>hidden</think>81"
                 "</response>\n</think>")
        frames = await self.finish(await self.begin(plan, reply, tool="auto", thinking="low"))
        self.assertEqual([r["rattle_phase"] for r in self.wire], ["plan", "answer"])
        self.assertEqual(frames[-1]["reasoning_end"], "budget")
        self.assertEqual(frames[-1]["reasoning"], "x" * 48)
        self.assertEqual(frames[-1]["completion_tokens"], len(reply))
        self.assertEqual(frames[-1]["text"], "4081")
        self.assertTrue(any(f.get("text") == "40" for f in frames))
        self.assertTrue(all("4081".startswith(f.get("text", "")) for f in frames))
        self.assertNotIn("hidden", str(frames))
        self.assertNotIn("unconfirmed", str(frames))

    async def test_hidden_only_or_unclosed_block_does_not_poison_next_turn(self):
        for reply in ("<think>hidden", "<think>hidden</think>"):
            frames = await self.finish(await self.begin(reply), "error")
            self.assertIn("no answer", frames[-1]["message"])
            self.assertNotIn("hidden", str(frames))
        frames = await self.finish(await self.begin("OK<think>hidden"))
        self.assertEqual(frames[-1]["text"], "OK")
        self.assertNotIn("hidden", str(frames))
        frames = await self.finish(await self.begin("Next", owner="second"))
        self.assertEqual(frames[-1]["text"], "Next")

    async def test_echo_then_nested_thought_and_truncated_closer(self):
        reply = "<think><think>nested</think>outer</think>OK</thi"
        frames = await self.finish(await self.begin(reply, thinking="high"))
        self.assertEqual(frames[-1]["text"], "OK")
        self.assertEqual(frames[-1]["reasoning"], "outer")
        self.assertNotIn("nested", str(frames))
        self.assertTrue(all("OK".startswith(f.get("text", "")) for f in frames))

    async def test_late_close_replaces_unconfirmed_text_without_reopening_thinking(self):
        self.force_close = 48
        for tail in ("discard</think>42", "discard< / THINK >42", "<think>hidden</think>42",
                     "<response>42</response>discard", "42"):
            with self.subTest(tail=tail):
                frames = await self.finish(await self.begin("x" * 48 + "!" + tail, thinking="low"))
                self.assertEqual(frames[-1]["text"], "42")
                self.assertEqual(frames[-1]["reasoning"], "x" * 48)
                self.assertTrue(all("42".startswith(f.get("text", "")) for f in frames))
                self.assertFalse(any(f.get("thinking") for f in frames if f.get("completion_tokens", 0) > 48))

    async def test_stop_before_late_close_never_commits_unconfirmed_text(self):
        self.force_close = 48
        self.block = 54
        updates = []
        observe = self.app.gateway.Stream.observe

        def capture(stream, frame):
            if frame["type"] == "update":
                updates.append(frame["text_length"])
            observe(stream, frame)

        self.enterContext(patch.object(self.app.gateway.Stream, "observe", capture))
        response = await self.begin("x" * 48 + "!notes</think>answer", thinking="low")
        self.assertTrue(await asyncio.to_thread(self.pending.wait, WAIT))
        key = dict(id=self.body["id"])
        self.assertTrue((await self.app.cancel(post(key, "/stop")))["accepted"])
        self.resume.set()
        frames = await self.finish(response, "cancelled")
        self.assertEqual(updates, [0] * self.block)
        self.assertFalse(any(f.get("text") for f in frames))
        self.assertEqual(len(self.cancelled), 1)

    async def test_visible_second_tool_call_is_still_rejected_after_recovery(self):
        response = await self.begin('["calculate","4+6"]]', "10<think>hidden</think><tool_call>again",
                                    tool="auto")
        frames = await self.finish(response, "error")
        self.assertIn("second round", frames[-1]["message"])
        self.assertNotIn("hidden", str(frames))
        self.assertEqual([row["rattle_phase"] for row in self.wire], ["plan", "answer"])

    async def test_stop_inside_reopened_thought_drops_late_content_and_drains(self):
        self.block = len("OK<think>hidden")
        response = await self.begin("OK<think>hidden</think>late")
        self.assertTrue(await asyncio.to_thread(self.pending.wait, WAIT))
        key = dict(id=self.body["id"])
        self.assertTrue((await self.app.cancel(post(key, "/stop")))["accepted"])
        self.resume.set()
        frames = await self.finish(response, "cancelled")
        self.assertTrue(all("OK".startswith(f.get("text", "")) for f in frames))
        self.assertNotIn("hidden", str(frames))
        self.assertEqual(len(self.cancelled), 1)
        self.block = None
        frames = await self.finish(await self.begin("OK", owner="second"))
        self.assertEqual(frames[-1]["text"], "OK")

    async def test_reasoning_without_answer_is_actionable_and_recovers(self):
        frames = await self.finish(await self.begin("idea</think>", thinking="low"), "error")
        self.assertIn("no answer", frames[-1]["message"])
        self.assertFalse(any(f.get("text") for f in frames))
        frames = await self.finish(await self.begin("a < b and x < t"))
        self.assertEqual(frames[-1]["text"], "a < b and x < t")

    async def test_missing_controller_cannot_bypass_harness(self):
        self.app.AGENT = (self.bridge, Path(self.app.ROOT.name) / "missing")
        with redirect_stdout(StringIO()):
            await self.finish(await self.begin(), "error")
        self.assertFalse(self.wire)
        self.assertFalse(self.prompts)

    async def test_stop_while_waiting_for_first_token_retires_late_ticket(self):
        self.block = 0
        response = await self.begin("LATE", thinking="high")
        self.assertTrue(await asyncio.to_thread(self.pending.wait, WAIT))
        with self.assertRaises(HTTPException) as busy:
            await self.app.chat(post(dict(self.body, id=str(uuid4()))))
        self.assertEqual(busy.exception.status_code, 429)
        key = dict(id=self.body["id"])
        self.assertTrue((await self.app.cancel(post(key, "/stop")))["accepted"])
        self.resume.set()
        frames = await self.finish(response, "cancelled")
        self.assertFalse(any(f.get("text") or f.get("reasoning") or f.get("thinking") for f in frames))
        self.assertEqual(len(self.cancelled), 1)
        self.assertFalse((await self.app.cancel(post(key, "/stop")))["accepted"])
        self.block = None
        frames = await self.finish(await self.begin("OK", owner="second"))
        self.assertEqual(frames[-1]["text"], "OK")

    async def test_harness_eof_interrupts_pending_grant_without_visitor_stop(self):
        self.block = 0
        response = await self.begin("LATE")
        self.assertTrue(await asyncio.to_thread(self.pending.wait, WAIT))
        harness, = [proc for binary, proc in self.children if binary == self.bridge]
        provider, = self.servers
        harness.stdin.close()
        self.assertTrue(await asyncio.to_thread(provider.closed.wait, WAIT))
        self.resume.set()
        with redirect_stdout(StringIO()):
            frames = await self.finish(response, "error")
        self.assertFalse(any(f.get("text") for f in frames))
        self.assertEqual(len(self.cancelled), 1)

    async def test_stop_during_tool_wait_closes_grant_without_answer(self):
        loop = asyncio.get_running_loop()
        with self.stalled_tools() as listener:
            response = await self.begin('["calculate","77 * 53"]]', tool="auto")
            async with asyncio.timeout(WAIT):
                peer, _ = await loop.sock_accept(listener)
                with peer:
                    payload = bytearray()
                    while not payload.endswith(b"\n"):
                        part = await loop.sock_recv(peer, 4096)
                        self.assertTrue(part)
                        payload.extend(part)
                    self.assertEqual(json.loads(payload)["calls"],
                                     [{"tool": "calculate", "query": "77 * 53"}])
                    stop = await self.app.cancel(post(dict(id=self.body["id"]), "/stop"))
                    self.assertTrue(stop["accepted"])
                    self.assertEqual(await loop.sock_recv(peer, 1), b"")
            frames = await self.finish(response, "cancelled")
        self.assertEqual([row["rattle_phase"] for row in self.wire], ["plan"])
        self.assertFalse(any(f.get("text") for f in frames))

    async def test_stop_discards_undelivered_stream_and_final_snapshot(self):
        self.block = 1
        queued = asyncio.Event()
        produce = self.app.produce

        async def observe(body, tokens, stop, events):
            put = events.put_nowait

            def notify(frame):
                put(frame)
                if frame and frame.get("text") == "A":
                    queued.set()

            events.put_nowait = notify
            await produce(body, tokens, stop, events)

        self.app.produce = observe
        response = await self.begin("ALATE")
        await asyncio.wait_for(queued.wait(), WAIT)
        self.assertTrue(await asyncio.to_thread(self.pending.wait, WAIT))
        stop = await self.app.cancel(post(dict(id=self.body["id"]), "/stop"))
        self.assertTrue(stop["accepted"])
        self.resume.set()
        frames = await self.finish(response, "cancelled")
        self.assertFalse(any(f.get("text") or f.get("completion_tokens") for f in frames))
        self.assertEqual(len(self.cancelled), 1)

    async def test_broken_stream_stops_inflight_decode(self):
        self.block = 1
        response = await self.begin("ALATE")
        task = self.app.running[self.body["id"]][1]

        async def disconnect(message):
            if message["type"] == "http.response.body" and message.get("body"):
                if json.loads(message["body"]).get("text") == "A":
                    self.assertTrue(await asyncio.to_thread(self.pending.wait, WAIT))
                    raise OSError("visitor disconnected")

        async with asyncio.timeout(WAIT):
            with self.assertRaises(ClientDisconnect):
                await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, disconnect)
            self.resume.set()
            await task
        self.released()
        self.assertEqual(len(self.cancelled), 1)
