"""Exercise the remote validation packages locally, without Modal or a model."""

from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


def local_runner():
    spec = spec_from_file_location("validate", Path(__file__).resolve().parents[1] / "tools/validate.py")
    runner = module_from_spec(spec)
    modal = Mock()
    app = modal.App.return_value
    app.function.return_value = lambda f: SimpleNamespace(remote=f)
    app.local_entrypoint.return_value = lambda f: f
    with patch.dict(sys.modules, modal=modal):
        spec.loader.exec_module(runner)
    runner._qwen_snapshot = Mock(return_value="Qwen3-0.6B")
    return runner


class Validation(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.runner = local_runner()
        self.host = self.root / "sgl"
        self.worker = self.root / "executor"
        self.worker.write_bytes(b"\x7fELFmock")
        for name in ("sgl", "sgl.verdict", "front", "host_preflight.sh", "measure_guard.sh"):
            (self.root / name).write_bytes(b"checked")

    def stage(self, mode, module, **options):
        commands = []

        def run(argv, *, cwd=None, env=None, **kwargs):
            if argv[:3] == [sys.executable, "-m", module]:
                commands.append(argv[3:])
                root = Path(cwd)
                worker = Path(env["SGL_EXECUTOR"])
                self.assertEqual(worker, root / "executor")
                self.assertTrue(os.access(worker, os.X_OK))
                self.assertEqual(worker.read_bytes(), self.worker.read_bytes())
                imports = module
                if mode in self.runner.BLOCKS | {"mla-tier"}:
                    self.assertTrue((root / (module.replace(".", "/") + ".py")).exists())
                    imports = "tests.executor, tests.fixtures.driver"
                    if mode == "mla-tier":
                        imports += ", tests.reactor_worker"
                    if mode in {"gqa", "delta"}:
                        self.assertTrue((root / "tests/gqa_configs.json").exists())
                    if mode in {"delta", "dsa"}:
                        self.assertTrue(os.access(root / mode, os.X_OK))
                # Resolve transitive imports from the upload alone.
                subprocess.run([sys.executable, "-BES", "-c", f"import {imports}"], cwd=root, check=True)
            return SimpleNamespace(returncode=0, stdout=b'{"ok": true}')

        output = self.root / mode
        with patch.object(self.runner, "subprocess", Mock(run=run)), redirect_stdout(StringIO()):
            self.runner.main(str(self.host), mode=mode, out=str(output), **options)
        self.assertEqual(len(commands), 1)
        if mode in {"split", "gpu"}:
            evidence = "pd.json" if mode == "split" else "gpu.json"
            self.assertTrue(json.loads((output / evidence).read_text())["ok"])
        return commands[0]

    def test_native_packages(self):
        for mode, module in (("cpu", "tests.reactor_worker"), ("ranks", "tests.native_ranks"),
                             ("reactor", "tests.reactor_worker"),
                             ("gpu", "tests.gpu_correctness"), ("spec-native", "tests.native_modes"),
                             ("tier-native", "tests.native_modes"), ("split", "tests.split_peer")):
            with self.subTest(mode=mode):
                args = self.stage(mode, module, executor=str(self.worker))
                if mode not in {"cpu", "ranks"}:
                    self.assertIn("Qwen3-0.6B", args)
                if mode not in {"cpu", "reactor"}:
                    self.assertIn("./executor", args)

    def test_route_stages_native_tier_device(self):
        options = dict(controller=str(self.host), frontend=str(self.root / "front"))
        with self.assertRaisesRegex(ValueError, "executor"):
            self.stage("route", "tests.local_index", **options)
        args = self.stage("route", "tests.local_index", executor=str(self.worker), **options)
        self.assertEqual(args, ["./sgl", "./route", "--frontend", "./front"])

    def test_old_guard_with_matching_verdict_is_rejected_before_gpu_allocation(self):
        guard = self.root / "dsa"
        guard.write_bytes(b"previous-release")
        guard.with_suffix(".verdict").write_bytes(guard.read_bytes())
        guard.with_suffix(".inputs.sha256").write_text("0" * 64 + "  src/main.rt\n")
        with patch.object(self.runner.gpu, "remote") as remote:
            with self.assertRaisesRegex(ValueError, "stale dsa inputs"):
                self.runner.main(str(self.host), mode="dsa", controller=str(guard),
                                 executor=str(self.worker), out=str(self.root / "result"))
            remote.assert_not_called()

    def test_architecture_probes_keep_their_checked_guards_without_weights(self):
        for mode in self.runner.BLOCKS | {"mla-tier"}:
            with self.subTest(mode=mode):
                module = "tests.mla_copy" if mode == "mla-tier" else "tests." + mode.replace("-", "_")
                guard = {"controller": str(self.host)} if mode in {"delta", "dsa"} else {}
                args = self.stage(mode, module, executor=str(self.worker), **guard)
                self.assertIn("./executor", args)
                self.assertEqual("--guard" in args, bool(guard))
        with self.assertRaisesRegex(ValueError, "NIXL"):
            self.stage("mla-split", "tests.mla_copy")
        self.runner._qwen_snapshot.assert_not_called()

    def test_benchmark_requires_guards_and_linux_executor(self):
        options = dict(executor=str(self.worker), frontend=str(self.root / "front"))
        with self.assertRaisesRegex(ValueError, "guards"):
            self.stage("native", "bench.native_run", **options)
        options["guards"] = str(self.root)
        self.stage("native", "bench.native_run", **options)
        self.stage("resources", "bench.resource_run", **options)
        self.worker.write_bytes(b"wrong platform")
        with self.assertRaisesRegex(ValueError, "Linux ELF"):
            self.stage("native-scale", "bench.native_run", **options)

    def test_mismatched_host_verdict_stops_before_staging(self):
        self.host.write_bytes(b"modified after verification")
        with self.assertRaisesRegex(ValueError, "verdict mismatch"):
            self.stage("gpu", "tests.gpu_correctness", executor=str(self.worker))
        self.runner._qwen_snapshot.assert_not_called()
        self.assertFalse((self.root / "gpu").exists())
