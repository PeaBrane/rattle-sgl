"""In-memory Linux procfs fixtures. Does not sample any live PIDs."""

from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from bench import engine_resources as probe
from bench.resource_summary import check_window, comparison, launch_median


def stat(pid, parent, user, system=3, start=123, child=0, pages=128):
    fields = ["S", parent] + [0] * 9 + [user, system, child, child] + [0] * 4 + [start, 0, pages]
    return f"{pid} (sensitive )\n".encode() + b"\xff) " + " ".join(map(str, fields)).encode()


def mapping(pss=512):
    return (f"00400000-00404000 r--p 00000000 00:00 0 /private/path\n"
            f"Rss: 1024 kB\nPss: {pss} kB\nPss_Dirty: 9 kB\n"
            f"Private_Clean: 64 kB\nPrivate_Dirty: 192 kB\n").encode()


class EngineResources(unittest.TestCase):
    def setUp(self):
        self.files = {
            "1/stat": stat(1, 0, 5000), "2/stat": stat(2, 1, 20),
            "3/stat": stat(3, 2, 5), "4/stat": stat(4, 3, 1),
            "5/stat": stat(5, 1, 40), "6/stat": stat(6, 1, 999999),
            "2/smaps_rollup": mapping(), "3/smaps": mapping() * 2,
            "4/smaps_rollup": mapping(), "5/smaps_rollup": mapping(),
        }
        self.roots = {"core": 2, "worker": 5}
        self.enterContext(patch.object(probe.os, "sysconf", {"SC_CLK_TCK": 100, "SC_PAGE_SIZE": 4096}.get))
        self.enterContext(patch.object(Path, "iterdir", lambda p: [p / str(i) for i in range(1, 7)]))
        files = self.files

        def open_file(file, mode):
            name = str(file.relative_to("/proc"))
            if name not in files:
                raise FileNotFoundError(name)
            data = files[name]
            return BytesIO(data.pop(0) if isinstance(data, list) else data)

        self.enterContext(patch.object(Path, "open", open_file))
        self.before = probe.snapshot(self.roots)

    def delta(self):
        return probe.delta(self.before, probe.snapshot(self.roots), 4)

    def test_nested_members_and_disjoint_roles(self):
        self.files.update({"2/stat": stat(2, 1, 22, child=99999), "4/stat": stat(4, 3, 1, 4),
                           "5/stat": stat(5, 1, 45), "5/smaps_rollup": mapping(768)})
        report = self.delta()
        self.assertTrue(all(report["valid"].values()), report)
        self.assertEqual(report["process_count"], 4)
        self.assertEqual(report["cpu_ms_per_request"], 20)
        self.assertEqual(report["roles"]["core"]["cpu_ms_per_request"], 7.5)
        self.assertEqual(report["roles"]["worker"]["pss_mib"], .75)
        self.assertEqual(report["pss_mib"], 2.75)
        self.assertEqual(report["private_mib"], 1.25)
        self.assertEqual(report["rss_mib"], 5)
        self.assertNotIn("sensitive", json.dumps(self.before))
        self.assertNotIn("private/path", json.dumps(self.before))

    def test_cpu_measurement_excludes_maps_scan(self):
        self.files["2/stat"] = [stat(2, 1, 20), stat(2, 1, 40)]
        opening = probe.snapshot(self.roots, opening=True)
        self.files["2/stat"] = [stat(2, 1, 50), stat(2, 1, 70)]
        closing = probe.snapshot(self.roots)
        self.assertEqual(probe.delta(opening, closing, 4)["cpu_ms_per_request"], 25)

    def test_stalled_counter_scan_is_inside_timing_guard(self):
        clock = 0
        scan = probe._scan

        def delayed_read(roots):
            nonlocal clock
            clock += 200_000_000
            return scan(roots)

        with patch.object(probe.time, "monotonic_ns", side_effect=lambda: clock):
            start = probe.snapshot(self.roots, opening=True)
            with patch.object(probe, "_scan", side_effect=delayed_read):
                end = probe.snapshot(self.roots)
        self.assertEqual(end["monotonic_ns"] - start["monotonic_ns"], 200_000_000)

    def test_limited_procfs(self):
        del self.files["3/smaps"]
        report = self.delta()
        self.assertIsNone(report["pss_mib"])
        self.assertIsNone(report["private_mib"])
        self.assertEqual(report["rss_mib"], 3.5)
        self.assertIsNone(report["cpu_ms_per_request"])
        self.assertTrue(report["valid"]["tree"])
        self.files["3/stat"] = stat(3, 2, 8, pages=0)
        report = self.delta()
        self.assertIsNone(report["rss_mib"])
        self.assertEqual(report["cpu_ms_per_request"], 7.5)

        self.files["3/status"] = b"Name: sensitive\nVmRSS: 2048 kB\n"
        report = self.delta()
        self.assertEqual(report["rss_mib"], 5)
        self.assertIsNone(report["pss_mib"])

    def test_no_synthetic_private_or_pss(self):
        for pid in self.roots.values():
            self.files[f"{pid}/smaps_rollup"] = mapping().replace(b"Private_Dirty: 192 kB", b"")
        report = self.delta()
        self.assertIsNone(report["private_mib"])
        self.assertEqual(report["pss_mib"], 2.5)
        for pid in range(2, 6):
            self.files[f"{pid}/smaps_rollup"] = mapping(0)
        self.assertIsNone(self.delta()["pss_mib"])

    def test_truncated_smaps(self):
        self.files["3/smaps"] += mapping().replace(b"Pss: 512 kB\n", b"")
        report = self.delta()
        self.assertIsNone(report["pss_mib"])
        self.assertEqual(report["private_mib"], 1.5)

    def test_refuse_churn_and_pid_reuse(self):
        for change in (stat(4, 3, 200, start=124), stat(4, 2, 200), stat(4, 1, 200),
                       stat(4, 3, 200, start=0), [stat(4, 3, 200), stat(4, 3, 200, start=222)]):
            with self.subTest(change=change):
                self.files["4/stat"] = change
                report = self.delta()
                self.assertFalse(any(report["valid"].values()))
                self.assertIsNone(report["cpu_ms_per_request"])
                self.assertIsNone(report["pss_mib"])
        self.files["4/stat"] = stat(4, 3, 1)
        self.assertFalse(probe.snapshot({"a": 2, "b": 4})["valid"]["tree"])
        self.assertFalse(probe.snapshot({"missing": 77})["valid"]["tree"])

    def test_counter_regression_missing_and_zero(self):
        for value in (stat(2, 1, 19, 100), stat(2, 1, "-")):
            self.files["2/stat"] = value
            report = self.delta()
            self.assertIsNone(report["cpu_ms_per_request"])
            self.assertTrue(report["valid"]["pss"])
        for pid, parent in ((2, 1), (3, 2), (4, 3), (5, 1)):
            self.files[f"{pid}/stat"] = stat(pid, parent, 0, 0)
        self.assertFalse(probe.snapshot(self.roots)["valid"]["cpu"])
        with self.assertRaises(ValueError):
            probe.delta(self.before, self.before, 0)


class ResourceControls(unittest.TestCase):
    def test_bad_device_window_cannot_hide_behind_median(self):
        for invalid in (0, -1, float("inf"), float("nan")):
            costs = [100, 75, launch_median([75] * 11 + [invalid]), 100]
            self.assertFalse(comparison(costs, True)["qualified"])

    def test_both_orders_and_repeats_matter(self):
        self.assertTrue(comparison([100, 94, 95, 100], True)["qualified"])
        for costs in ([100, 92, 96, 100], [100, 70, 80, 100], [110, 70, 70, 97],
                      [100, 70, None, 100], [100, 70, float("nan"), 100]):
            with self.subTest(costs=costs):
                self.assertFalse(comparison(costs, True)["qualified"])
        self.assertFalse(comparison([100, 70, 70, 100], False)["qualified"])

    def test_changed_ticket_even_with_matching_count(self):
        tasks = [dict(sha256=str(i), answer=str(i + 10000000)) for i in range(68)]
        reference = dict(requests=tasks, cached=384)
        traces = [dict(prompt_sha256=q["sha256"], answer=q["answer"], cached=384) for q in tasks]
        window = dict(traces=traces, requests=64)
        check_window(window, reference, "base")
        traces[-1] = traces[0]
        with self.assertRaisesRegex(ValueError, "input or answer"):
            check_window(window, reference, "base")


if __name__ == "__main__":
    unittest.main()
