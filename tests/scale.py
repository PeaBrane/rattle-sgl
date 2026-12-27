"""CPU fixtures for the matched concurrency and output-length pilot."""

from contextlib import ExitStack, contextmanager, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Barrier, Lock, Thread
import unittest

from bench import native, native_run, scale
from tests.native_bench import jsonl, server


class Pieces:
    def encode(self, text, *, add_special_tokens=False):
        return [int.from_bytes(piece.encode(), "big")
                for piece in re.findall(r" ?[A-Za-z]+|.", text, re.S)]

    def decode(self, ids, **_):
        return b"".join(i.to_bytes((i.bit_length() + 7) // 8, "big") for i in ids).decode()


class Fixture:
    def __init__(self, fault):
        self.fault = fault
        self.stats = dict.fromkeys((*native.IDLE, *native.COUNTERS, "max_batch"), 0)
        self.forward = 0
        self.lock = Lock()
        self.gate = Barrier(4, timeout=5)
        self.plans = scale.schedule(False)

    def post(self, payload, arm, pages):
        tokenizer = Pieces()
        prompt = payload["prompt"]
        budget = payload["max_tokens"]
        decoded = tokenizer.decode(prompt)
        mailbox = int(re.search(r"Inbox (\d+)", decoded)[1])
        plan = self.plans[mailbox - 5000]
        message = decoded.rsplit("Email:\n", 1)[1].split("\n> ", 1)[0]
        text = tokenizer.decode(tokenizer.encode(message)[:budget])
        with self.lock:
            hits = 0
            for length in range(16, len(prompt), 16):
                prefix = tuple(prompt[:length])
                if prefix in pages:
                    hits = length
                pages.add(prefix)
            if arm == "candidate":
                self.stats["hits"] += hits
                self.stats["terminals"] += 1
                self.stats["max_batch"] = max(self.stats["max_batch"], plan["clients"])
                self.forward += len(range(hits, len(prompt), 128)) + budget - 1
                if self.fault == "missing_hit" and hits:
                    self.stats["hits"] -= 16
        if hits and plan["clients"] == 4:
            self.gate.wait()
        if "Ticket 1800\n" in decoded:
            if self.fault == "both_wrong" or (self.fault == "diverge" and arm == "candidate"):
                text = "Wrong" + text[5:]
            if self.fault == "short":
                budget -= 1
        usage = dict(prompt_tokens=len(prompt), completion_tokens=budget)
        if arm == "base" and hits:
            usage["prompt_tokens_details"] = dict(cached_tokens=hits)
        return dict(model=native.PAYLOAD["model"], choices=[dict(index=0, text=text, finish_reason="length")],
                    usage=usage)


@contextmanager
def engine(fixture, arm):
    pages = set()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, *_):
            pass

        def do_POST(self):
            if self.path == "/flush_cache?timeout=3" and arm == "base":
                pages.clear()
                body = b""
            elif self.path == "/v1/completions":
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                body = json.dumps(fixture.post(payload, arm, pages)).encode()
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer((native.HOST, 0), Handler) as http:
        thread = Thread(target=http.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield http.server_port
        finally:
            http.shutdown()
            thread.join()


def simulate(out, fault=None, smoke=True):
    fixture = Fixture(fault)
    with ExitStack() as stack, redirect_stdout(StringIO()):
        ports = {arm: stack.enter_context(engine(fixture, arm)) for arm in ("base", "candidate")}
        ports["metrics"] = stack.enter_context(server(fixture, "metrics"))
        result = scale.run(Pieces(), out.parent, out, ports, smoke=smoke)
    return result, fixture


class Scale(unittest.TestCase):
    def test_full_matrix_and_device_receipts(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "pilot"
            result, fixture = simulate(out, smoke=False)
            manifest = json.loads((out / "manifest.json").read_text())
            suffix = max(r["tokens"] - m["cached"] for m in jsonl(out / "workload.jsonl")
                         for r in m["requests"][1:])
            self.assertLessEqual(suffix, manifest["rattle_prefill_per_row"])
            self.assertLessEqual(4 * ((suffix + 15) // 16 * 16), manifest["sglang_prefill_per_batch"])
            self.assertTrue(result["correct"], result["failures"])
            self.assertEqual(result["decision"], "no_claim")
            plans = json.loads((out / "manifest.json").read_text())["schedule"]
            self.assertEqual({(p["clients"], p["output_tokens"]) for p in plans}, {(1, 16), (4, 16), (1, 32), (4, 32)})
            traces = jsonl(out / "requests.jsonl")
            self.assertEqual(len(traces), 16 * 2 * 25)
            trials = jsonl(out / "trials.jsonl")
            for cell in result["cells"]:
                for phase, other in (("aa", "repeat"), ("ab", "candidate")):
                    orders = [p["order"] for p in plans if p["cell"] == cell and p["phase"] == phase]
                    self.assertCountEqual(orders, [["base", other], [other, "base"]])
            for plan in plans:
                pair = plan["pair"]
                groups = []
                for arm in plan["order"]:
                    rows = [r for r in traces if r["pair"] == pair and r["arm"] == arm and r["stage"] == "timed"]
                    self.assertEqual(len(rows), 20)
                    self.assertEqual(len({r["lane"] for r in rows}), plan["clients"])
                    self.assertTrue(all(r["connection_reused"] and r["correct"] for r in rows))
                    groups.append([r["prompt_sha256"] for r in rows])
                    trial, = [t for t in trials if t["arm"] == arm and t["pair"] == pair]
                    self.assertEqual(trial["timed_correct"], len(rows))
                    self.assertAlmostEqual(trial["metrics"]["output_tokens_per_s"] * trial["wall_http_s"],
                                           plan["output_tokens"] * len(rows))
                self.assertEqual(*groups)

            report = dict(host_exit=0, worker_exit=0, drain={"draining": True}, final_metrics=fixture.stats)
            line = f"device receipts forward={fixture.forward} decode=0 pd=0 dp=0 spill=0 restore=0 scrub=0\n"
            native_run.validate_device(report, line, out)
            for bad in ("", line * 2, line.replace("spill=0", "spill=1"), line.replace(str(fixture.forward), "1")):
                with self.assertRaises(ValueError):
                    native_run.validate_device(report, bad, out)

    def test_smoke_rejects_even_matching_wrong_answers(self):
        for fault in ("diverge", "both_wrong"):
            with self.subTest(fault=fault), TemporaryDirectory() as tmp:
                summary, _ = simulate(Path(tmp) / "pilot", fault)
                self.assertEqual(list(summary["cells"]), ["c1-o16"])
                self.assertTrue(summary["complete"])
                self.assertEqual(summary["decision"], "validation_failed")
                errors = {f["error"] for f in summary["failures"]}
                self.assertIn("incorrect clean message", errors)
                self.assertEqual("rendered text mismatch" in errors, fault == "diverge")

    def test_missing_cache_page_or_truncated_output_stops_pilot(self):
        for fault, reason in (("missing_hit", "Rattle hits"), ("short", "completion_tokens")):
            with self.subTest(fault=fault), TemporaryDirectory() as tmp:
                summary, _ = simulate(Path(tmp) / "pilot", fault)
                self.assertFalse(summary["complete"])
                self.assertEqual(summary["decision"], "validation_failed")
                self.assertIn(reason, summary["failures"][0]["error"])

    def test_throughput_counts_overlap_once_and_includes_idle_gaps(self):
        rows = [dict(start_ns=start, http_elapsed_ns=elapsed) for start, elapsed in
                ((0, 12), (2, 7), (18, 8), (10, 10))]
        wall, rates = scale.timings(rows, 2, 16)
        self.assertEqual(wall, 26e-9)
        self.assertEqual(rates["requests_per_s"], 4 / wall)
        self.assertEqual(rates["latency_p95_ms"], 12e-6)
        with self.assertRaisesRegex(ValueError, "overlap"):
            scale.timings(rows[:1] + rows[2:], 2, 16)
