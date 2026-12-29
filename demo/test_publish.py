"""Release boundary tests. No app import, network or credentials."""
import ast
from unittest import TestCase
from unittest.mock import Mock

from demo.publish import LITE, PUBLIC, publish, release


class Publish(TestCase):
    def test_review_before_binary_or_commit(self):
        api = Mock()
        api.whoami.return_value = {"name": "PeaBrane"}
        info = api.space_info.return_value
        info.id, info.sdk, info.sha = LITE, "gradio", "new"
        info.runtime.hardware = info.runtime.requested_hardware = "zero-a10g"
        info.siblings = [Mock(rfilename="app.py")]
        binary = Mock()
        for expected, error in (("old", "Review"), ("new", "empty Space")):
            with self.assertRaisesRegex(SystemExit, error):
                publish(api, LITE, expected, "nemotron", binary)
        binary.read_bytes.assert_not_called()
        api.add_space_secret.assert_not_called()
        api.create_commit.assert_not_called()

    def test_consistent_artifacts(self):
        for hybrid in (False, True):
            artifacts = release(hybrid)
            self.assertEqual(set(artifacts), set(PUBLIC))
            for name in (f for f in artifacts if f.endswith(".py")):
                ast.parse(artifacts[name])
            self.assertIn(f"HYBRID = {hybrid}".encode(), artifacts["app.py"])
            self.assertEqual(b"Nemotron 3" in artifacts["index.html"], hybrid)
            self.assertEqual(b"NVIDIA-Nemotron" in artifacts["README.md"], hybrid)
            self.assertEqual(b'data-ephemeral hidden' in artifacts["index.html"], hybrid)
            self.assertEqual(b'id="search-control" hidden' in artifacts["index.html"], not hybrid)
            self.assertNotIn(b"TAVILY_API_KEY", b"".join(artifacts.values()))
