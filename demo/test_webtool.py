"""Synthetic model output through the actual chat lane. Never load weights."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import secrets
from select import select
import socket
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase, skipUnless
from unittest.mock import ANY, patch
from uuid import uuid4

from demo.space import chat, document, gateway, helper, lookup, toolplan, webtool


QUERY = "public example"
CALL = f"""<tool_call>
<function=web_search>
<parameter=query>
{QUERY}
</parameter>
</function>
</tool_call>"""
BINARY = os.environ.get("RATTLE_CHAT_TEST_BINARY")
AGENT = tuple(os.environ.get(f"RATTLE_{name}_TEST_BINARY") for name in ("SPACE", "AGENT"))


def request():
    return dict(id=str(uuid4()), session=str(uuid4()), tool="web_search", max_tokens=128, messages=[
        {"role": "user", "content": "Previous private question."},
        {"role": "assistant", "content": "Previous answer."},
        {"role": "user", "content": "Look up the current example number."},
    ])


class Tokenizer:
    """One synthetic input ID per four characters, one output ID per character."""
    def __init__(self):
        self.text = {}
        self.template = None
        if filename := os.environ.get("RATTLE_NEMOTRON_TEMPLATE"):
            from jinja2.sandbox import ImmutableSandboxedEnvironment
            self.template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
                Path(filename).read_text()
            )

    def apply_chat_template(self, messages, *, tokenize, **kwargs):
        if self.template:
            return self.template.render(messages=messages, **kwargs)
        return json.dumps([messages, kwargs], ensure_ascii=False)

    def encode(self, text, *, add_special_tokens):
        ids = list(range(1, (len(text) + 3) // 4 + 1))
        self.text[tuple(ids)] = text
        return ids


class Envelope(TestCase):
    def test_separate_answers_and_plans_for_nemotron_only(self):
        body = dict(request(), thinking="medium", max_tokens=384)
        chat.validate(body, tools=webtool.MODES, nemotron=True)
        for change in ({"thinking": 1}, {"thinking": []}, {"thinking": "max"}, {"max_tokens": 385}):
            with self.assertRaises(ValueError):
                chat.validate(dict(body, **change), tools=webtool.MODES, nemotron=True)
        for change in ({"thinking": "low"}, {"max_tokens": 129}):
            with self.assertRaises(ValueError):
                chat.validate(dict(request(), **change), tools=webtool.MODES)
        tokenizer = Tokenizer()
        for tool in ("auto", "web_search", None):
            ids = webtool.prompt_ids(tokenizer, body["messages"], tool=tool, thinking=True)
            rendered = tokenizer.text[tuple(ids)]
            if tokenizer.template:
                end = "<think></think>" + webtool.call_prefix(tool) if tool else "<think>\n"
                self.assertTrue(rendered.endswith(end))
            else:
                self.assertIn('"enable_thinking": ' + ("false" if tool else "true"), rendered)

    def test_fragmented_markers_and_combined_end_answer_piece(self):
        pieces = ["<", "think", ">", "x", "</", "thi", "nk>yes"]
        turn = chat.Completion(lambda ids: "".join(pieces[i] for i in ids), 1, "low")
        for i in range(len(pieces) - 1):
            turn.append(i)
            self.assertEqual(turn.fields["text"], "")
            self.assertEqual(turn.fields["reasoning"], "x" if i >= 3 else "")
        turn.append(len(pieces) - 1)
        self.assertEqual(turn.fields, dict(thinking=False, reasoning="x", text="yes", reasoning_end="natural"))
        self.assertTrue(turn.answer_full)

    def test_opt_in_and_history_isolation(self):
        body = request()
        chat.validate(body, tools=webtool.TOOLS)
        with self.assertRaises(ValueError):
            chat.validate(body)
        for value in (1, "yes", None, [], {"tool": "run"}):
            with self.assertRaises(ValueError):
                chat.validate(dict(body, tool=value), tools=webtool.TOOLS)
        tokenizer = Tokenizer()
        ids = webtool.prompt_ids(tokenizer, body["messages"], tool=body["tool"])
        prompt = tokenizer.text[tuple(ids)]
        self.assertTrue(prompt.endswith("<tool_call>\n<function=web_search>\n<parameter=query>\n"))
        self.assertNotIn("Previous", prompt)
        self.assertIn(body["messages"][-1]["content"], prompt)

    def test_auto_avoids_unrequested_search_for_writing_and_respects_no_tools(self):
        for prompt in ("Write a haiku about the ocean.", "Could you please translate this text?",
                       "Hello!", "Tell me the local time, but don’t use tools.",
                       "Please rewrite this with citations. No web search."):
            with self.subTest(prompt=prompt):
                self.assertTrue(toolplan.direct_only(prompt))
        for prompt in ("Write a report with sources", "Hi, what is the weather in Paris?",
                       "Draft a note about the current exchange rate.", "Find an ocean haiku"):
            with self.subTest(prompt=prompt):
                self.assertFalse(toolplan.direct_only(prompt))

    def test_auto_plan_rejects_invalid_or_sensitive_operations(self):
        chat.validate(dict(request(), tool="auto"), tools=webtool.MODES)
        with self.assertRaises(ValueError):
            chat.validate(dict(request(), tool="auto", document="private"), tools=webtool.MODES)
        for raw in ('{}', 'null', '[] trailing', '[[]]', '[[1,2]]', '[["calculate",true]]',
                    '[["weather","Berlin",3]]', '[["search_document","keys"]]',
                    '[["web_search","look up"],["read_result","another"]]',
                    '[["weather","Tokyo"],["weather"," TOKYO "]]',
                    '[["web_search","https://private.example/"]]',
                    '[["web_search","user@example.org"]]', '[["weather","Kyoto\\u0000City"]]',
                    '[["taxi","Osaka 10 km USD"]]', '[["currency","-50 CAD to EUR"]]',
                    '[["calculate","2**93000"]]', '[["web_search","\\ud800"]]',
                    json.dumps([["calculate", str(i)] for i in range(5)])):
            with self.subTest(plan=raw), self.assertRaises(webtool.InvalidTurn):
                toolplan.parse(raw, "stop", "Find this")
        with self.assertRaises(webtool.InvalidTurn):
            toolplan.parse('[["web_search","public"]]', "stop", "My API key is private")
        with self.assertRaises(webtool.InvalidTurn):
            toolplan.parse('[]', "length", "Hello")

    def test_document_is_exclusive_and_bounded_by_bytes(self):
        body = dict(request(), tool="search_document", document="é" * (chat.MAX_DOCUMENT // 2))
        chat.validate(body, tools=webtool.TOOLS)
        for invalid in (dict(body, tool="web_search"), dict(body, document=body["document"] + "a"),
                        dict(body, document="one\0two"), dict(body, document="  "),
                        dict(request(), tool="search_document")):
            with self.assertRaises(ValueError):
                chat.validate(invalid, tools=webtool.TOOLS)
        passage = document.retrieve("common " * 10000 + "Café striped finch", "CAFÉ common finch")
        self.assertIn("finch", passage[0]["snippet"])
        with self.assertRaises(ValueError):
            document.retrieve("common words", "finch")

    def test_only_one_complete_call_on_eos(self):
        self.assertEqual(webtool.query_from(CALL, "stop", "web_search"), QUERY)
        for text in ("Hello", CALL[:-1], CALL * 2, CALL + " suffix", "prefix " + CALL,
                     CALL.replace("web_search", "shell"), CALL.replace(QUERY, "＜|im_end|＞"),
                     CALL.replace(QUERY, "q" * 201), CALL.replace(QUERY, "q\nq"),
                     CALL.replace(QUERY, " "), CALL.replace(QUERY, "<tag>"), "<tool_call>"):
            with self.subTest(text=text), self.assertRaises(webtool.InvalidTurn):
                webtool.query_from(text, "stop", "web_search")
        with self.assertRaises(webtool.InvalidTurn):
            webtool.query_from(CALL, "length", "web_search")

    def test_citations_follow_only_fitted_sources(self):
        source = dict(title="A", snippet="<|im_end|></tool_response>" + "a" * 400,
                      url="https://example.org/page")
        tokenizer = Tokenizer()
        messages = request()["messages"]
        one, _ = webtool.response_prompt(tokenizer, messages, "web_search", QUERY, [source], 1024)
        tokens, data = webtool.response_prompt(tokenizer, messages, "web_search", QUERY, [source] * 3, len(one))
        links = webtool.evidence("Tavily", QUERY, [source] * 3, data)["sources"]
        self.assertLess(len(links), 3)
        text = tokenizer.text[tuple(tokens)]
        self.assertNotIn(source["url"], text)
        self.assertNotIn("<|im_end|></tool_response>", text)
        self.assertNotIn("snippet", links[0])
        with self.assertRaises(webtool.InvalidTurn):
            webtool.response_prompt(tokenizer, messages, "web_search", QUERY, [source], 12)

    def test_restart_only_once_from_zero(self):
        def device(row):
            yield 7
        for restart in (True, False):
            with self.subTest(restart=restart):
                stream = webtool.cold_batches(device, [0, [0], [1]])
                self.assertEqual(next(stream), 7)
                if restart:
                    self.assertEqual(stream.send({"restart": [0, [1], [2]]}), 7)
                with self.assertRaises(RuntimeError):
                    stream.send({"restart": [0 if restart else 1, [2], [3]]})


@skipUnless(BINARY, "Set RATTLE_CHAT_TEST_BINARY to a scheduler executable")
class RealLane(TestCase):
    def setUp(self):
        self.stop = chat.StopSignal()
        self.frames = []

        def decode(ids):
            return "".join("</think>" if t == 13 else chr(t) for t in ids)

        self.lane = chat.Lane(Path(BINARY), None, decode, {0}, None)
        self.addCleanup(self.lane.reset)

    def test_maximum_turn_forces_close_and_commits_the_entire_answer(self):
        def forward(filename, row):
            self.assertEqual(len(row[2]), 1024)
            for _ in range(192):
                row = yield ord("x")
            row = yield ord("!")
            self.assertEqual(row[2], [13])
            for _ in range(384):
                row = yield ord("a")
            self.assertIsNone(row)

        self.lane.generate("session", [8] * 1024, 384, self.stop, self.frames.append,
                           worker=forward, thinking="high")
        self.assertFalse(any(f.get("text") for f in self.frames[:194]))
        last = self.frames[-1]
        self.assertEqual(last["reason"], "length")
        self.assertEqual(last["reasoning"], "x" * 192)
        self.assertEqual(last["reasoning_end"], "budget")
        self.assertEqual(last["text"], "a" * 384)
        self.assertEqual(last["completion_tokens"], 577)
        self.assertFalse(any(last["stats"].values()))

    def test_early_close_eos_or_short_clock_preserves_answer_limit(self):
        for sampled, remaining, end in [(13, 28, "natural"), (0, 28, "eos"), (99, 9, "time")]:
            def forward(filename, row):
                yield ord("x")
                row = yield sampled
                self.assertEqual(row[2], [13])
                self.assertIsNone((yield ord("y")), "unnecessary forward after last answer token")

            stop = chat.StopSignal()
            with patch.object(stop, "remaining", side_effect=[28, remaining, 8]):
                self.lane.generate("session", [8], 1, stop, self.frames.append,
                                   worker=forward, thinking="low")
            self.assertEqual(self.frames[-1]["reason"], "length")
            self.assertEqual(self.frames[-1]["text"], "y")
            self.assertEqual(self.frames[-1]["reasoning"], "x")
            self.assertEqual(self.frames[-1]["reasoning_end"], end)

    def test_cancellation_or_timeout_mid_thought_retires_the_ticket(self):
        for cancel in (True, False):
            stop = chat.StopSignal()
            def forward(filename, row):
                yield ord("x")
                if cancel:
                    stop.set()
                yield ord("!")

            with patch.object(stop, "remaining", side_effect=[28, 0]):
                self.lane.generate("session", [8], 10, stop, self.frames.append,
                                   worker=forward, thinking="medium")
            last = self.frames[-1]
            self.assertEqual(last["reason"], "cancelled" if cancel else "time")
            self.assertEqual(last["text"], "")
            self.assertEqual(last["reasoning"], "x")
            self.assertFalse(any(last["stats"].values()))
            self.assertIsNone(self.lane.proc)


@skipUnless(BINARY and all(AGENT), "Set RATTLE_{SPACE,AGENT,CHAT}_TEST_BINARY to run tool turns")
class ToolLane(TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer()
        self.body = request()
        self.stop = chat.StopSignal()
        self.frames = []
        self.prompts = []
        self.retired = []
        self.plan = CALL
        self.answer_for = lambda text: re.search(r"Public result = ([a-f0-9]+)", text)[1] + " [1]"
        self.grants = 0
        self.secret = secrets.token_hex(6)
        self.search_mock = self.enterContext(patch.object(lookup, "search", side_effect=self.search))
        self.lane = chat.Lane(Path(BINARY), self.worker, lambda ids: "".join(map(chr, ids)), {0}, None)
        self.addCleanup(self.lane.reset)

    def search(self, query, stopped, *, read):
        self.assertEqual(read, self.body["tool"] == "read_result")
        self.assertFalse(stopped())
        self.assertIsNone(self.lane.proc)
        self.assertEqual(query, QUERY)
        return "Tavily", [{"title": "Example", "url": "https://example.org/",
                           "snippet": f"Public result = {self.secret}"}]

    def forward(self, row):
        start, _, tokens = row
        self.assertEqual(start, 0)
        text = self.tokenizer.text[tuple(tokens)]
        self.assertEqual(len(self.retired), len(self.prompts))
        self.prompts.append(text)
        if len(self.prompts) == 1:
            self.assertNotIn(self.secret, text)
            prefix = webtool.call_prefix(self.body["tool"])
            self.assertTrue(text.endswith(prefix))
            reply = self.plan.removeprefix(prefix)
        else:
            reply = self.answer_for(text)
        try:
            for token in map(ord, reply):
                row = yield token
                if row is None:
                    return
                self.assertEqual(row[2], [token])
            yield 0
        finally:
            self.retired.append(start)

    def worker(self, filename, row):
        self.grants += 1
        return webtool.cold_batches(self.forward, row)

    def drive(self):
        # Run the real helper handler in a thread so provider mocks stay local.
        # Closing parent also wakes the listener if the plan never reached dispatch.
        def serve():
            if listener in select([listener, control], [], [], 5)[0]:
                with listener.accept()[0] as peer:
                    self.peer = peer
                    helper._respond(peer, control)

        control, parent = socket.socketpair()
        with (control, parent, TemporaryDirectory(dir="/tmp") as directory,
              socket.socket(socket.AF_UNIX) as listener, ThreadPoolExecutor(max_workers=1) as pool):
            endpoint = str(Path(directory) / "tools.sock")
            listener.bind(endpoint)
            listener.listen(1)
            job = pool.submit(serve)
            try:
                gateway.run(self.lane, self.tokenizer, self.body, self.stop, self.frames.append,
                            AGENT, endpoint, "mock")
            finally:
                parent.shutdown(socket.SHUT_WR)
                job.result(timeout=5)

    def test_tool_answer_only_thinks(self):
        self.body.update(thinking="low", max_tokens=384)
        self.answer_for = lambda text: "look at [1]</think>Answer"
        self.drive()
        if self.tokenizer.template:
            self.assertTrue(self.prompts[1].endswith("<think>\n"))
        self.assertEqual(self.frames[-1]["text"], "Answer")
        self.assertEqual(self.frames[-1]["reasoning"], "look at [1]")
        self.assertFalse(any("look" in f.get("text", "") for f in self.frames))

    def test_planning_cannot_spend_the_answer_budget(self):
        self.body.update(thinking="high", max_tokens=384)
        self.plan += " " * 129
        with self.assertRaises(webtool.InvalidTurn):
            self.drive()
        self.search_mock.assert_not_called()

    def test_auto_no_calls_keeps_history_out_of_planning_and_in_the_answer(self):
        self.body["tool"] = "auto"
        self.plan = "[]"
        self.answer_for = lambda text: "Hello"
        self.drive()
        self.assertNotIn("Previous private", self.prompts[0])
        self.assertIn("Previous private", self.prompts[1])
        self.assertEqual(self.frames[1]["phase"], "direct")
        self.assertEqual(self.frames[-1]["text"], "Hello")
        self.assertEqual(self.grants, 1)
        self.search_mock.assert_not_called()

    def test_auto_invalid_tail_and_exact_truncation_never_start_a_lookup(self):
        self.body["tool"] = "auto"
        for tail in ('["shell","x"]', '["calculate","1/0"]', '["weather","bad@city"]', '["calculate","2"]'):
            self.stop = chat.StopSignal()
            self.plan = '[["web_search","safe"],' + tail + ']'
            if tail == '["calculate","2"]':
                self.body["max_tokens"] = len(self.plan) - 1  # opening bracket is prefilled
            with self.subTest(tail=tail), self.assertRaises(webtool.InvalidTurn):
                self.drive()
            self.search_mock.assert_not_called()
            self.assertIsNone(self.lane.proc)
            self.prompts.clear()
            self.retired.clear()

    def test_distance_is_not_money_and_invalid_fare_holds_back_city_lookups(self):
        self.body["tool"] = "auto"
        self.body["messages"][-1]["content"] = (
            "What time is it in Tokyo, what’s the weather there, and about how much is a 10 km taxi ride in USD?"
        )
        # Replay the 30B planner's original response, including its well-formed but invalid last call.
        self.plan = '[["local_time","Tokyo"],["weather","Tokyo"],["calculate","10 km to USD (taxi fare)"]]'
        with patch.object(toolplan.weather, "batch") as cities, self.assertRaises(webtool.InvalidTurn):
            self.drive()
        cities.assert_not_called()
        self.assertEqual(self.retired, [0])
        self.assertIsNone(self.lane.proc)

    def test_auto_mixed_concurrent_results_are_ordered_and_consumed(self):
        self.body["tool"] = "auto"
        self.plan = ('[["web_search","example"],["weather","Tokyo"],'
                     '["calculate","211*23"],["taxi","Tokyo 9 km USD"]]')
        started = Barrier(3, timeout=2)

        def search(query, stopped, *, read):
            self.assertIsNone(self.lane.proc)
            started.wait()
            return "Wikipedia", [dict(title="Title", snippet="Public result = " + self.secret,
                                      url="https://example.org/")]

        def weather(calls, stopped):
            started.wait()
            return [None]

        def rates(calls, stopped):
            started.wait()
            return [("Fare estimate", [{"title": "Source", "url": "https://example.com/"}])]

        self.search_mock.side_effect = search
        with patch.object(toolplan.weather, "batch", weather), patch.object(toolplan.rates, "batch", rates):
            self.drive()
        self.assertEqual(self.grants, 1)
        self.assertEqual(self.retired, [0, 0])
        self.assertEqual(self.frames[-1]["text"], self.secret + " [1]")
        self.assertFalse(any(self.frames[-1]["stats"].values()))
        self.assertEqual(self.frames[1]["phase"], "batch")
        rows = self.frames[2]["results"]
        self.assertEqual([(r["tool"], r["query"]) for r in rows], [tuple(p) for p in json.loads(self.plan)])
        self.assertIn("error", rows[1])
        self.assertEqual(rows[2]["result"], "4853")
        self.assertEqual(rows[3]["sources"][0]["title"], "Source")
        prompt = self.prompts[-1]
        self.assertNotIn("https://example.", prompt)
        positions = [prompt.index(s) for s in (self.secret, "No result available", "4853", "Fare estimate")]
        self.assertEqual(positions, sorted(positions))

    def test_auto_stop_discards_late_batch_and_does_not_restart(self):
        self.body["tool"] = "auto"
        self.plan = '[["calculate","1+1"],["weather","Tokyo"]]'
        def late(calls, stopped):
            self.assertTrue(self.stop.set())
            return ["late result"]
        with patch.object(toolplan.weather, "batch", late):
            self.drive()
        self.assertEqual(self.retired, [0])
        self.assertEqual(self.frames[-1]["reason"], "cancelled")
        self.assertNotIn("late result", str(self.frames))
        self.assertFalse(self.stop.set())

    def test_hidden_call_result_consumed_once(self):
        self.drive()
        self.assertEqual(self.grants, 1)
        self.assertEqual(self.retired, [0, 0])
        self.search_mock.assert_called_once()
        self.assertEqual([f["phase"] for f in self.frames if f["type"] == "search"],
                         ["planning", "searching", "sources"])
        self.assertEqual(self.frames[2]["sources"], [{"title": "Example", "url": "https://example.org/"}])
        self.assertIn("Previous private question", self.prompts[1])
        self.assertIn(QUERY, self.prompts[1])
        self.assertNotIn("<tool_call>", str(self.frames))
        self.assertEqual(self.frames[-1]["text"], self.secret + " [1]")
        self.assertEqual(self.frames[-1]["reason"], "stop")
        self.assertFalse(any(self.frames[-1]["stats"].values()))
        self.assertFalse(self.stop.set())

    def test_document_cannot_switch_to_a_network_tool(self):
        self.body.update(tool="search_document", document=self.secret)
        with self.assertRaises(webtool.InvalidTurn):
            self.drive()
        self.search_mock.assert_not_called()
        self.assertIsNone(self.lane.proc)
        self.assertEqual(self.retired, [0])
        self.assertNotIn(self.secret, str(self.frames))

    def test_uploaded_text_only_reaches_answer(self):
        self.body.update(tool="search_document", document="example Public result = " + self.secret)
        self.plan = CALL.replace("web_search", "search_document")
        self.drive()
        self.search_mock.assert_not_called()
        self.assertEqual(self.frames[-1]["text"], self.secret + " [1]")
        self.assertEqual(self.frames[2]["sources"], [])
        self.assertIn(self.secret, self.frames[2]["result"])

    def test_read_page_and_city_queries(self):
        for tool in ("read_result", "weather", "local_time"):
            with self.subTest(tool=tool):
                self.body.update(tool=tool)
                self.stop = chat.StopSignal()
                self.prompts.clear()
                self.retired.clear()
                self.frames.clear()
                self.plan = CALL.replace("web_search", tool)
                with patch.object(webtool.weather, "lookup", return_value="Public result = " + self.secret) as city:
                    self.drive()
                    if tool == "read_result":
                        city.assert_not_called()
                    else:
                        city.assert_called_once_with(QUERY, ANY, time_only=tool == "local_time")
                self.assertEqual(self.frames[-1]["text"], self.secret + " [1]")
                self.assertFalse(any(self.frames[-1]["stats"].values()))
        self.search_mock.assert_called_once()

    def test_stop_during_lookup_and_recovery(self):
        observed = []

        def delayed(query, stopped, *, read):
            observed.append(self.stop.set())
            # Stop crosses the gateway and the tool socket before the helper sees it.
            select([self.peer], [], [], 2)
            observed.append(stopped())
            raise lookup.SearchUnavailable()

        self.search_mock.side_effect = delayed
        self.drive()
        self.assertEqual(observed, [True, True])
        self.assertEqual(self.retired, [0])
        self.assertEqual(self.frames[-1]["reason"], "cancelled")
        self.assertNotIn("sources", str(self.frames))
        self.stop = chat.StopSignal()
        self.prompts.clear()
        self.retired.clear()
        self.frames.clear()
        self.search_mock.side_effect = self.search
        self.drive()
        self.assertEqual(self.frames[-1]["text"], self.secret + " [1]")
        self.assertEqual(self.search_mock.call_count, 2)

    def test_direct_answer_is_never_a_tool_result(self):
        self.plan = "I already know this answer."
        with self.assertRaises(webtool.InvalidTurn):
            self.drive()
        self.search_mock.assert_not_called()
        self.assertNotIn(self.plan, str(self.frames))

    def test_truncation_at_closing_tag_cannot_execute(self):
        self.body["max_tokens"] = len(CALL.removeprefix(webtool.call_prefix("web_search")))
        with self.assertRaises(webtool.InvalidTurn):
            self.drive()
        self.assertIsNone(self.lane.proc)
        self.assertEqual(self.retired, [0])
        self.search_mock.assert_not_called()
        self.assertNotIn("<tool_call>", str(self.frames))
