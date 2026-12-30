"""Exercise the shared client without a checkpoint, torch or a GPU."""
from contextlib import closing
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from runtime import engine


class Session(TestCase):
    def setUp(self):
        self.lib = Mock()
        self.lib.sgl_open.return_value = self.lib.sgl_close.return_value = 0
        self.lib.sgl_step.return_value = 17
        self.lib.sgl_error.return_value = b"invalid device row"
        self.enterContext(patch.object(engine, "_cuda"))
        self.enterContext(patch.object(engine, "_library", return_value=self.lib))
        self.enterContext(patch.object(engine, "_manifest", return_value={"synthetic": [16]}))
        self.client = object.__new__(engine.Engine)
        self.client.library = "test"
        self.client.directory = Path("checkpoint")
        self.client.weights = {}
        self.client.hybrid = False

    def test_offline_grant_does_not_list_the_remote_tree(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / "generation_config.json").write_text('{"eos_token_id": [3, 7]}')

            def snapshot(name, *, revision, local_files_only=False, **_):
                if not local_files_only:
                    raise AssertionError("Attempted a Hub lookup before acquiring the grant")
                self.assertEqual((name, revision), engine.QWEN)
                return directory

            hub = SimpleNamespace(constants=SimpleNamespace(HF_HUB_OFFLINE=True),
                                  snapshot_download=snapshot)
            with patch.dict("sys.modules", huggingface_hub=hub,
                            transformers=SimpleNamespace(AutoTokenizer=Mock())):
                self.assertEqual(engine.Engine(False).eos, {3, 7})

    def test_partial_page_continuation_commits_only_after_finish(self):
        for finish in (True, False):
            self.lib.reset_mock()
            with closing(self.client.steps("file", (15, [6], [41]))) as steps:
                self.assertEqual(next(steps), 17)
                self.assertEqual(steps.send((16, [6, 5], [17])), 17)
                self.lib.sgl_close.assert_not_called()
                if finish:
                    with self.assertRaises(StopIteration):
                        steps.send(None)
            self.lib.sgl_close.assert_called_once_with(int(finish))
            self.assertEqual(json.loads(self.lib.sgl_step.call_args.args[0]), [16, [6, 5], [17]])

    def test_new_cold_pass_releases_prior_state_before_open(self):
        self.client.hybrid = True
        with closing(self.client.steps(None, (0, [3], [12, 15]))) as steps:
            next(steps)
            steps.send({"restart": (0, [2], [5])})
            self.assertEqual([call[0] for call in self.lib.mock_calls],
                             ["sgl_open", "sgl_step", "sgl_close", "sgl_open", "sgl_step"])
            self.lib.sgl_step.return_value = -1
            with self.assertRaisesRegex(RuntimeError, "invalid device row"):
                steps.send((1, [2], [17]))
        self.assertEqual(self.lib.sgl_close.call_count, 2)
        self.lib.sgl_close.assert_called_with(0)
