"""Synthetic HTTP and decision checks for the native warm-prefix benchmark."""

from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from bench import native


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode("ascii"))


class Words:
    def encode(self, text, *, add_special_tokens):
        return [int.from_bytes(x.encode()) for x in re.findall(r"[a-zA-Z]+|[^a-zA-Z]", text)]


class Fixture:
    def __init__(self, fault=None):
        self.fault = fault
        self.stats = dict.fromkeys((*native.IDLE, *native.COUNTERS), 0)
        self.posts = {"base": [], "candidate": []}
        self.prefixes = {"base": set(), "candidate": set()}

    def completion(self, arm, port, body):
        self.posts[arm].append((port, body))
        prompt = json.loads(body)["prompt"]
        prefix = tuple(prompt[:-1])
        hits = len(prefix) if prefix in self.prefixes[arm] else 0
        self.prefixes[arm].add(prefix)
        usage = {"prompt_tokens": len(prompt), "completion_tokens": 1}
        text = str(prompt[-1])
        if self.fault == "wrong_order":
            usage["completion_tokens"] = 8
            text = "00000000"
        if arm == "candidate":
            self.stats["terminals"] += 1
            self.stats["hits"] += hits
            if self.fault == "missing_hit" and len(self.posts[arm]) == native.WARMUP_REQUESTS + 1:
                self.stats["hits"] -= 16
            if self.fault == "wrong_text":
                text += "?"
        else:
            usage["prompt_tokens_details"] = {"cached_tokens": hits}
        return {
            "model": native.PAYLOAD["model"],
            "choices": [{"text": text, "finish_reason": "length", "index": 0}],
            "usage": usage,
        }


@contextmanager
def server(fixture, role):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, *_):
            pass

        def send_json(self, result):
            body = json.dumps(result).encode("ascii")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if role != "metrics" or self.path != "/metrics":
                self.send_error(404)
                return
            self.send_json(fixture.stats)

        def do_POST(self):
            if role == "metrics" or self.path != "/v1/completions":
                self.send_error(404)
                return
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_json(fixture.completion(role, self.client_address[1], body))

    with ThreadingHTTPServer((native.HOST, 0), Handler) as http:
        thread = Thread(target=http.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield http.server_port
        finally:
            http.shutdown()
            thread.join()


def jsonl(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def synthetic_run(out, fault=None):
    fixture = Fixture(fault)
    with ExitStack() as stack:
        ports = {role: stack.enter_context(server(fixture, role)) for role in native.PORTS}
        with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            if fault == "wrong_order":
                result = native.run(Words(), out.parent, out, "pilot", ports, output_tokens=8, tickets=True)
            else:
                result = native.run(Tokenizer(), out.parent, out, "pilot", ports)
    return result, fixture


class NativeBenchmark(unittest.TestCase):
    def test_support_tickets_have_unique_cache_suffixes_and_answer_keys(self):
        for mode in native.PLANS:
            schedule, count = native.trial_plan(mode)
            roots = set()
            for plan in schedule:
                record, queries = native.extraction(Words(), mode, plan["pair"], count, 8)
                root = tuple(record["prefix_token_ids"][:16])
                self.assertNotIn(root, roots)
                roots.add(root)
                self.assertEqual(len({q.answer for q in queries}), count + native.WARMUP_REQUESTS)
                self.assertEqual(len({q.sha256 for q in queries}), len(queries))
                for query in queries:
                    self.assertRegex(query.answer, r"^[0-9]{8}$")
                    self.assertIn(f"#{query.answer}", query.suffix)
                    self.assertEqual(json.loads(query.body)["max_tokens"], 8)
                    self.assertEqual(query.cached % 16, 0)

    def test_wrong_eight_digit_answer_fails_before_pairing(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "result"
            summary, _ = synthetic_run(out, "wrong_order")
            trace, = jsonl(out / "requests.jsonl")
        self.assertEqual(summary["decision"], "validation_failed")
        self.assertEqual(trace["text"], "00000000")
        self.assertIn("order extraction mismatch", trace["error"])

    def test_paired_pilot_sends_identical_payloads_over_persistent_connections(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "result"
            summary, fixture = synthetic_run(out)
            manifest = json.loads((out / "manifest.json").read_text())
            traces = jsonl(out / "requests.jsonl")
            workload = jsonl(out / "workload.jsonl")
        self.assertTrue(summary["correct"])
        self.assertEqual(summary["decision"], "no_claim")
        self.assertEqual([pair["phase"] for pair in manifest["schedule"]], ["aa", "aa", "ab", "ab"])
        groups = {}
        for trace in traces:
            groups.setdefault((trace["pair"], trace["arm"]), []).append(trace)
        for plan in manifest["schedule"]:
            pair = plan["pair"]
            first, second = (groups[pair, arm] for arm in plan["order"])
            self.assertEqual(len(first), 24)
            self.assertEqual([row["prompt_sha256"] for row in first], [row["prompt_sha256"] for row in second])
            self.assertEqual([row["text"] for row in first], [row["text"] for row in second])
            self.assertEqual(sum(row["stage"] == "timed" for row in first), 20)
        for burst in fixture.posts.values():
            for start in range(0, len(burst), 24):
                self.assertEqual(len({port for port, _ in burst[start:start + 24]}), 1)
                if start:
                    self.assertNotEqual(burst[start - 1][0], burst[start][0])
            for _, raw in burst:
                digest = hashlib.sha256(raw).hexdigest()
                payload = json.loads(raw)
                prefix = payload.pop("prompt")
                self.assertEqual(payload, native.PAYLOAD)
                self.assertEqual(len(prefix), 513)
                self.assertTrue(any(
                    row["prefix_token_ids"] == prefix[:-1] and any(
                        req["suffix_token_id"] == prefix[-1] and req["sha256"] == digest
                        for req in row["requests"]
                    ) for row in workload
                ))
        self.assertEqual(fixture.stats["hits"], 2 * 23 * 512)
        self.assertEqual(fixture.stats["terminals"], 2 * 24)

    def test_a_single_missing_page_invalidates_the_run(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "result"
            summary, _ = synthetic_run(out, "missing_hit")
            last = jsonl(out / "requests.jsonl")[-1]
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["decision"], "validation_failed")
        self.assertEqual(last["stage"], "timed")
        self.assertEqual(last["rattle_hits"], 496)
        self.assertIn("expected 512 Rattle hit tokens", summary["failures"][0]["error"])

    def test_paired_output_mismatch_leaves_a_failed_pair(self):
        with TemporaryDirectory() as temp:
            summary, _ = synthetic_run(Path(temp) / "result", "wrong_text")
        self.assertEqual(summary["decision"], "validation_failed")
        self.assertEqual(summary["pairs"][-1]["text_mismatch_ids"], list(range(24)))

    def test_reported_sglang_cache_hits_are_checked(self):
        response = {
            "model": native.PAYLOAD["model"],
            "choices": [{"text": ":", "finish_reason": "length", "index": 0}],
            "usage": {"prompt_tokens": 513, "completion_tokens": 1},
        }
        self.assertEqual(native.check_completion(response, "base", True), (":", None))
        with self.assertRaisesRegex(ValueError, "expected completion_tokens=8"):
            native.check_completion(response, "base", True, output_tokens=8)
        with self.assertRaisesRegex(ValueError, "missing SGLang cache report"):
            native.check_completion(response, "base", False)
        response["usage"]["prompt_tokens_details"] = {"cached_tokens": 496}
        with self.assertRaisesRegex(ValueError, "expected 512 SGLang cache hits"):
            native.check_completion(response, "base", False)

    def test_confirmation_requires_all_rate_and_latency_gates(self):
        def pairs(
            aa_base=1.0, aa_repeat=1.0, ab_base=1.23, ab_candidate=1.23, p95_ratio=0.95,
            aa_outlier=None,
        ):
            schedule, count = native.trial_plan("confirm")
            self.assertEqual(count, 64)
            self.assertEqual(len(schedule), 20)
            cohort = []
            for plan in schedule:
                aa = plan["phase"] == "aa"
                other = "repeat" if aa else "candidate"
                if aa:
                    rate = aa_base if plan["order"][0] == "base" else aa_repeat
                    if aa_outlier is not None and not cohort:
                        rate = aa_outlier
                else:
                    rate = ab_base if plan["order"][0] == "base" else ab_candidate
                latency = 1.0 if aa else p95_ratio
                ratios = dict(requests_per_s=rate, latency_p50_ms=1 / rate, latency_p95_ms=latency)
                cohort.append({
                    **plan, "ratios": ratios, "text_mismatch_ids": [],
                    "metrics": {"base": dict.fromkeys(ratios, 1.0), other: ratios},
                })
            return cohort

        self.assertEqual(native.summarize("confirm", pairs(), [])["decision"], "speedup")
        for inputs, gate in (
            ({"aa_base": 1.06, "aa_repeat": 1.06}, "aa_median_within_5_percent"),
            ({"aa_outlier": 1.21}, "aa_every_pair_within_20_percent"),
            ({"aa_base": 1.11, "aa_repeat": 0.89}, "aa_each_order_median_within_10_percent"),
            ({"ab_candidate": 1.00}, "ab_each_order_median_above_1"),
            ({"ab_candidate": 1.04}, "ab_rate_ratio_ci95_lower_above_1_05"),
            ({"p95_ratio": 1.06}, "ab_p95_latency_median_regression_at_most_5_percent"),
        ):
            with self.subTest(gate=gate):
                result = native.summarize("confirm", pairs(**inputs), [])
                self.assertEqual(result["decision"], "no_claim")
                self.assertFalse(result["gates"][gate])
                self.assertTrue(result["correct"])


if __name__ == "__main__":
    unittest.main()
