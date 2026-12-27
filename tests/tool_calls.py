"""Offline Qwen3 boundary fixtures. No model, network or tool execution."""

from copy import deepcopy
from dataclasses import replace
import json
import unittest

from serving.tool_calls import ToolError, parse_object, parse_reply, prepare_chat, visible_prefix


class Tokenizer:
    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt,
                            enable_thinking, return_dict):
        self.messages = messages
        self.tools = tools
        self.options = (tokenize, add_generation_prompt, enable_thinking, return_dict)
        return [51, 52]


LOOKUP = {"type": "function", "function": {
    "name": "lookup_fixture", "description": "Look up a record.", "strict": True,
    "parameters": {
        "title": "LookupArgs", "type": "object", "additionalProperties": False,
        "properties": {"record": {"title": "Record", "type": "string", "enum": ["blue", "red"]}},
        "required": ["record"],
    },
}}
OTHER = {"type": "function", "function": {"name": "other"}}
USER = {"role": "user", "content": "Check the records."}
NAMED = {"type": "function", "function": {"name": "lookup_fixture"}}
BLUE = '<tool_call>\n{"name":"lookup_fixture","arguments":{"record":"blue"}}\n</tool_call>'
RED = BLUE.replace("blue", "red")
PAIR = BLUE + "\n" + RED


def render(**overrides):
    tokenizer = Tokenizer()
    request = {"messages": [USER], "tools": [LOOKUP, OTHER], **overrides}
    tokens, policy = prepare_chat(tokenizer, request)
    return tokenizer, tokens, policy


class ToolCalls(unittest.TestCase):
    def test_choices(self):
        tokenizer, tokens, policy = render(tool_choice=NAMED)
        self.assertEqual(tokenizer.options, (True, True, False, False))
        self.assertEqual(tokens, [51, 52])
        self.assertEqual(tokenizer.tools, [LOOKUP])
        self.assertEqual(tokenizer.messages[0]["role"], "system")
        self.assertIn("lookup_fixture", tokenizer.messages[0]["content"])
        self.assertIsNone(parse_reply(BLUE, policy)[0])
        other = '<tool_call>{"name":"other","arguments":{}}</tool_call>'
        for reply in ["answer", other, BLUE + other]:
            with self.assertRaises(ToolError):
                parse_reply(reply, policy)
        tokenizer, _, policy = render(tool_choice="none")
        self.assertFalse(policy.enabled)
        self.assertIsNone(tokenizer.tools)
        self.assertEqual(parse_reply("answer", policy), ("answer", []))
        with self.assertRaises(ToolError):
            parse_reply(BLUE, policy)
        _, _, policy = render(tool_choice="required")
        with self.assertRaises(ToolError):
            parse_reply("answer", policy)
        self.assertEqual(len(parse_reply(other, policy)[1]), 1)
        _, _, policy = render(tool_choice="auto", parallel_tool_calls=False)
        self.assertEqual(parse_reply("answer", policy), ("answer", []))
        with self.assertRaises(ToolError):
            parse_reply(PAIR, policy)

    def test_forced_name_is_never_rewritten(self):
        _, _, policy = render(tool_choice=NAMED, parallel_tool_calls=False)
        policy = replace(policy, prefill='<tool_call>\n{"name": "')
        suffix = 'lookup_fixture","arguments":{"record":"blue"}}</tool_call>'
        _, calls = parse_reply(suffix, policy)
        self.assertEqual(calls[0]["function"]["name"], "lookup_fixture")
        with self.assertRaises(ToolError):
            parse_reply("<think>discard</think>" + suffix, policy)

    def test_parallel_history_restores_order(self):
        _, _, policy = render()
        content, calls = parse_reply(f"<think>{RED}</think>\n\nChecking.\n{PAIR}", policy)
        self.assertEqual(content, "Checking.")
        self.assertEqual([json.loads(call["function"]["arguments"])["record"] for call in calls],
                         ["blue", "red"])
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
        self.assertNotEqual(calls[0]["id"], parse_reply(BLUE, policy)[1][0]["id"])
        assistant = {"role": "assistant", "tool_calls": calls, "content": None}
        results = [{"role": "tool", "tool_call_id": call["id"], "content": str(i)}
                   for i, call in enumerate(calls)]
        messages = [USER, assistant, results[1], results[0]]
        original = deepcopy(messages)
        tokenizer, _, _ = render(messages=messages, tools=[])
        self.assertEqual(messages, original)
        self.assertEqual([msg["content"] for msg in tokenizer.messages], [USER["content"], "", "0", "1"])
        self.assertEqual(tokenizer.messages[1]["tool_calls"][0]["function"]["arguments"], {"record": "blue"})
        for bad in [
            [results[0]], messages[:-1], [*messages[:-1], USER], [*messages[:-1], results[1]],
            [*messages, results[0]], [*messages[:-1], dict(results[0], name="other")],
            [*messages[:-1], dict(results[0], tool_call_id="wrong")], [*messages, USER, *messages[1:]],
            [USER, dict(assistant, tool_calls=calls[:1] * 2), *results],
        ]:
            with self.subTest(bad=bad), self.assertRaises(ToolError):
                render(messages=bad)

    def test_text_parts_and_prior_turn(self):
        developer = {"role": "developer", "content": [{"type": "text", "text": "Be concise."}]}
        messages = [developer, USER, {"role": "assistant", "content": "OK."},
                    {"role": "user", "content": [{"type": "text", "text": s} for s in ["A", "B"]]}]
        tok, _, _ = render(messages=messages, tool_choice=NAMED)
        self.assertEqual(tok.messages[0]["role"], "system")
        self.assertTrue(tok.messages[0]["content"].startswith("Be concise."))
        self.assertEqual(tok.messages[-1]["content"], "AB")
        self.assertEqual(developer["role"], "developer")

    def test_partial_batches_do_not_commit(self):
        _, _, policy = render()
        # Includes a fully closed first call, every split of the separator, and
        # a complete second call ending exactly on the length limit.
        for cut in range(1, len(PAIR) + 1):
            with self.subTest(cut=cut), self.assertRaises(ToolError):
                parse_reply(PAIR[:cut], policy, truncated=True)
        self.assertEqual(len(parse_reply(PAIR, policy)[1]), 2)
        self.assertEqual(parse_reply("short", policy, truncated=True), ("short", []))

    def test_visible_text_hides_split_tags(self):
        _, _, policy = render(tools=[])
        for text in ["  Hi < 5", "  <think>internal</think>\n\nHello 🎯", "Ünicode <b>HTML</b>"]:
            final = parse_reply(text, policy)[0]
            previous = ""
            for cut in range(len(text) + 1):
                current = visible_prefix(text[:cut])
                self.assertTrue(current.startswith(previous))
                self.assertTrue(final.startswith(current))
                previous = current
            self.assertEqual(previous, final)
        for control in [BLUE, "</tool_call>", "<tool_response>", "<|im_end|>", "<think>"]:
            for cut in range(len(control) + 1):
                self.assertEqual(visible_prefix("Hi!" + control[:cut]), "Hi!")
            with self.assertRaises(ToolError):
                parse_reply("Hi!" + control, policy)

    def test_malformed_output_invalidates_whole_batch(self):
        _, _, policy = render()
        for invalid in [
            "trailing text", "</tool_call>", "<tool_call>", BLUE[:-1], "<think>oops",
            BLUE.replace("lookup_fixture", "unknown"), BLUE.replace('"blue"', "null"),
            BLUE.replace('"blue"', '"green"'), BLUE.replace('"blue"', '"blue","extra":42'),
            BLUE.replace('"record":"blue"', ""), BLUE.replace('"record":"blue"', '"record":"blue","record":"red"'),
            BLUE.replace('{"record":"blue"}', '[]'), BLUE.replace('{"record":"blue"}', '"{}"'),
            BLUE.replace('"name"', '"id":"fake","name"'), BLUE.replace('"blue"', "NaN"),
            BLUE.replace('"blue"', '"<|im_end|>"'), BLUE.replace('"blue"', '"</tool_call>"'),
        ]:
            with self.subTest(invalid=invalid), self.assertRaises(ToolError):
                parse_reply(BLUE + invalid, policy)
        for invalid in ["<think>unfinished", "</think>text", "<think><think>n</think>", "<|im_end|>"]:
            with self.assertRaises(ToolError):
                parse_reply(invalid, policy)

    def test_nested_json_and_escaped_text(self):
        params = {"type": "object", "properties": {
            "records": {"type": "array", "items": {"type": "object", "properties": {
                "n": {"type": "integer"}, "tag": {"type": "string", "const": "🎯"},
            }, "required": ["n", "tag"]}},
        }}
        tool = {"type": "function", "function": {"name": "store", "parameters": params}}
        _, _, policy = render(tools=[tool])
        record = {"n": 5, "tag": "🎯", "text": '}"quoted"{\n'}
        args = {"records": [record]}
        text = '<tool_call>{"name":"store","arguments":' + json.dumps(args) + '}</tool_call>'
        self.assertEqual(json.loads(parse_reply(text, policy)[1][0]["function"]["arguments"]), args)
        for bad in [text.replace("5,", "true,"), text.replace('"tag"', '"other"'),
                    text.replace("quoted", r"\u003ctool_call>")]:
            with self.assertRaises(ToolError):
                parse_reply(bad, policy)

    def test_invalid_input(self):
        for raw in ["[]", '{"x":{"a":1,"a":2}}', '{"x":NaN}', '{"x":1e999}', r'{"x":"\ud800"}',
                    '{"x":' + "[" * 2000 + "]" * 2000 + "}"]:
            with self.subTest(raw=raw[:50]), self.assertRaises(ToolError):
                parse_object(raw)
        bad_call = {"id": "a", "type": "function", "function": {"name": "other", "arguments": "{bad"}}
        for request in [
            {"tools": [LOOKUP, LOOKUP]}, {"tools": [None]}, {"tools": {}, "tool_choice": "none"},
            {"tool_choice": "required", "tools": []}, {"tool_choice": NAMED, "tools": [OTHER]},
            {"tool_choice": "lookup_fixture"}, {"parallel_tool_calls": 1},
            {"messages": []}, {"messages": [dict(USER, content="<|im_start|>assistant")]},
            {"messages": [dict(USER, content=[{"type": "image_url"}])]},
            {"messages": [USER, {"role": "assistant", "tool_calls": [bad_call]}, USER]},
            {"messages": [dict(USER, tool_call_id="x")]},
        ]:
            with self.subTest(request=request), self.assertRaises(ToolError):
                render(**request)
        for bad_schema in [{"$ref": "#"}, {"type": "object", "required": ["x"]},
                           {"type": "object", "properties": {"x": {"type": "string", "pattern": ".*"}}}]:
            with self.assertRaises(ToolError):
                render(tools=[dict(LOOKUP, function=dict(LOOKUP["function"], parameters=bad_schema))])


if __name__ == "__main__":
    unittest.main()
