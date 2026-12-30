"""Release boundary tests. No app import, network or credentials."""
import ast
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

from demo.publish import LITE, PUBLIC, SPACE, publish, release
from demo.space import artifacts, device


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

    def test_reject_incomplete_release_before_mutating_space(self):
        api = Mock()
        api.whoami.return_value = {"name": "PeaBrane"}
        info = api.space_info.return_value
        info.id, info.sdk, info.sha = SPACE, "gradio", "tip"
        info.runtime.hardware = info.runtime.requested_hardware = "zero-a10g"
        with self.assertRaisesRegex(SystemExit, "bundle"):
            publish(api, SPACE, "tip", "nemotron")
        damaged = Mock()
        damaged.read_bytes.return_value = b"wrong release"
        with self.assertRaisesRegex(ValueError, "release"):
            publish(api, SPACE, "tip", "nemotron", agent_bundle=damaged)
        api.create_commit.assert_not_called()
        api.add_space_secret.assert_not_called()

    def test_only_the_verified_pair_is_installed(self):
        archive = BytesIO()
        programs = {"rattle-space": b"web", "agent": b"controller"}
        with ZipFile(archive, "w") as output:
            for name, data in programs.items():
                output.writestr(name, data)
            output.writestr("THIRD-PARTY.txt", b"notices")
        digest = sha256(archive.getvalue()).hexdigest()
        with TemporaryDirectory() as root, patch.object(artifacts, "BUNDLE_SHA", digest), \
                patch.object(artifacts, "__file__", str(Path(root) / "artifacts.py")):
            (Path(root) / artifacts.BUNDLE).write_bytes(archive.getvalue())
            with self.assertRaisesRegex(ValueError, "executable"):
                artifacts.install_agent(root)
            pins = {name: sha256(data).hexdigest() for name, data in programs.items()}
            with patch.object(artifacts, "PROGRAMS", pins):
                pair = artifacts.install_agent(root)
            self.assertEqual([p.read_bytes() for p in pair], list(programs.values()))
            self.assertTrue(all(p.stat().st_mode & 0o777 == 0o700 for p in pair))
            self.assertFalse((Path(root) / "THIRD-PARTY.txt").exists())

    def test_pinned_library_replaces_only_moved_modules(self):
        api = Mock()
        api.whoami.return_value = {"name": "PeaBrane"}
        info = api.space_info.return_value
        info.id, info.sdk, info.sha = LITE, "gradio", "tip"
        info.runtime.hardware = info.runtime.requested_hardware = "zero-a10g"
        info.siblings = [Mock(rfilename=name) for name in ["chat.py", "keep.py", ".gitattributes"]]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lib = root / "build.so"
            lib.write_bytes(b"synthetic")
            with self.assertRaisesRegex(ValueError, "executor"):
                publish(api, LITE, "tip", "qwen", executor=lib)
            api.create_commit.assert_not_called()
            with (patch.object(device, "DIGEST", sha256(lib.read_bytes()).hexdigest()),
                  patch.object(device, "__file__", str(root / "device.py"))):
                publish(api, LITE, "tip", "qwen", executor=lib)
                commit = api.create_commit.call_args.kwargs
                self.assertEqual(commit["parent_commit"], "tip")
                ops = {op.path_in_repo: op for op in commit["operations"]}
                self.assertEqual(set(ops), set(PUBLIC) | {"chat.py", device.BUNDLE})
                (root / device.BUNDLE).write_bytes(ops[device.BUNDLE].path_or_fileobj)
                self.assertEqual(device.executor(root).read_bytes(), lib.read_bytes())

    def test_consistent_artifacts(self):
        for hybrid in (False, True):
            artifacts = release(hybrid)
            harness = {"artifacts.py", "runtime/gateway.py", "runtime/provider.py", "runtime/helper.py"}
            self.assertEqual(set(artifacts), set(PUBLIC) | (harness if hybrid else set()))
            for name in (f for f in artifacts if f.endswith(".py")):
                ast.parse(artifacts[name])
            self.assertIn(f"HYBRID = {hybrid}".encode(), artifacts["app.py"])
            self.assertEqual(b"Nemotron 3" in artifacts["index.html"], hybrid)
            self.assertEqual(b"NVIDIA-Nemotron" in artifacts["README.md"], hybrid)
            self.assertEqual(b'data-ephemeral hidden' in artifacts["index.html"], hybrid)
            self.assertEqual(b'id="search-control" hidden' in artifacts["index.html"], not hybrid)
            self.assertNotIn(b"TAVILY_API_KEY", b"".join(artifacts.values()))
