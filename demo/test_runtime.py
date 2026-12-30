"""CPU checks for the local CLI through the shared scheduler and chat template."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from demo.test_lifecycle import RELEASED, scheduler
from runtime import __main__ as cli


class LocalTurn(TestCase):
    def setUp(self):
        self.tokenizer = Mock()
        self.tokenizer.apply_chat_template.return_value = "rendered"
        self.tokenizer.encode.return_value = [1, 2]
        self.tokenizer.decode.side_effect = lambda ids, **kw: "".join(
            {13: "</think>", 4: "ok\ufffd"}[i] for i in ids
        )
        self.engine = Mock(tokenizer=self.tokenizer, eos={0}, kv_bytes=32, model_name="fixture")
        self.factory = Mock(return_value=self.engine)
        self.enterContext(patch.dict(sys.modules, {
            "runtime.engine": SimpleNamespace(Engine=self.factory),
        }))

    def invoke(self, *args):
        result = StringIO()
        with redirect_stdout(result):
            cli.main(["--scheduler", sys.executable, "--max-tokens", "1", *args])
        return result.getvalue()

    def test_raw_qwen_prompt_and_private_cache_cleanup(self):
        files = []

        def steps(filename, row):
            self.assertEqual(row, (0, [0], [1, 2]))
            self.assertIsNone((yield 4))
            files.append(Path(filename))
            self.assertNotEqual(files[0].parent, Path(sys.executable).resolve().parent)
            files[0].write_bytes(bytes(32))

        self.engine.steps = steps
        child = scheduler(("80 16 1 128", None), ("S 1 1 1 2", "1"),
                          ("P", "1 1 9 0 1 2 0 1 2"), ("M", "1 0 1 0 0 79 1"),
                          ("D 1 9 4 0", "2"), ("M", RELEASED))
        with patch("runtime.chat.subprocess.Popen", side_effect=child):
            self.assertEqual(self.invoke("--prompt", "Write a poem."), "ok\n")
        self.factory.assert_called_once_with(hybrid=False)
        self.tokenizer.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": "Write a poem."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        self.tokenizer.encode.assert_called_once_with("rendered", add_special_tokens=False)
        self.assertFalse(files[0].exists())

    def test_thinking_closes_on_eos_before_an_independent_answer_budget(self):
        def steps(filename, row):
            self.assertIsNone(filename)
            self.assertEqual((yield 0), (2, [0], [13]))
            self.assertIsNone((yield 4))

        self.engine.steps = steps
        self.engine.kv_bytes = None
        active = ("M", "1 0 1 0 0 79 1")
        child = scheduler(("80 16 1 1024", None), ("S 1 50 1 2", "1"),
                          ("P", "1 1 9 0 1 2 0 1 2"), active, ("D 1 9 13 0", "1"), active,
                          ("P", "1 1 10 2 1 1 0 13"), ("D 1 10 4 0", "1"), active,
                          ("P", "1 1 11 3 1 1 0 4"), ("D 1 11 0 1", "4"), ("M", RELEASED))
        with patch("runtime.chat.subprocess.Popen", side_effect=child):
            output = self.invoke("--model", "nemotron", "--prompt", "Explain", "--thinking", "low", "--json")
        self.factory.assert_called_once_with(hybrid=True)
        self.assertTrue(self.tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"])
        events = list(map(json.loads, output.splitlines()))
        self.assertEqual([e["type"] for e in events], ["start", "update", "update", "done"])
        self.assertEqual(events[-1]["reasoning_end"], "eos")
        self.assertEqual(events[-1]["reason"], "length")
        self.assertEqual(events[-1]["text"], "ok")

    def test_local_turn_outlives_a_hosted_grant(self):
        with patch("runtime.chat.monotonic", return_value=3) as clock:
            hosted, local = cli.chat.StopSignal(), cli.chat.StopSignal(timeout=None)
            self.assertGreater(hosted.remaining(), 0)
            self.assertGreater(local.remaining(), 0)
            clock.return_value = 40
            self.assertLess(hosted.remaining(), 0)
            self.assertGreater(local.remaining(), 0)
            self.assertTrue(local.set() and local.is_set())

    def test_auto_privacy_gate_and_document_tool_share_the_gateway(self):
        self.engine.kv_bytes = None
        args = ("--model", "nemotron", "--bridge", sys.executable, "--controller", sys.executable)
        requests = []

        def gateway(lane, tokenizer, body, stop, emit, binaries, endpoint, model):
            self.assertTrue(Path(endpoint).is_socket())
            self.assertEqual(model, "fixture")
            requests.append(body)
            emit(dict(type="done", text="ok"))

        with patch.object(cli.gateway, "run", gateway), TemporaryDirectory() as directory:
            document = Path(directory, "notes")
            document.write_text("private evidence")
            self.invoke(*args, "--prompt", "No tools please", "--tool", "auto")
            self.invoke(*args, "--prompt", "Summarize", "--tool", "search_document",
                        "--document", str(document))
        self.assertNotIn("tool", requests[0])
        self.assertEqual(requests[1]["document"], "private evidence")
        self.assertNotIn("private evidence", str(self.tokenizer.apply_chat_template.call_args))

    def test_invalid_combinations_fail_before_model_setup(self):
        for args in (("--thinking", "low"), ("--model", "nemotron", "--tool", "auto"),
                     ("--max-tokens", "129"), ("--document", "unused")):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as fail:
                self.invoke("--prompt", "Hello", *args)
            self.assertEqual(fail.exception.code, 2)
        self.factory.assert_not_called()
