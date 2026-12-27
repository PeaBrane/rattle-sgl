"""Compare warm HTTP completions on co-resident single-GPU servers."""

import argparse
from contextlib import ExitStack, closing
from dataclasses import dataclass
import hashlib
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import platform
import random
import statistics
import string
import sys
import time

from bench.compare import NOTES, append_jsonl, order_for, p95, phase_summary, write_json


HOST = "127.0.0.1"
PORTS = {"base": 30000, "candidate": 30001, "metrics": 30002}
PAYLOAD = {"model": "Qwen3-0.6B", "max_tokens": 1, "temperature": 0, "stream": False}
PREFIX_TOKENS = 512
WARMUP_REQUESTS = 4
PLANS = {"pilot": (2, 2, 20), "confirm": (8, 12, 64)}
AA_MEDIAN_BAND = (0.95, 1.05)
AA_PAIR_BAND = (0.8, 1.2)
AA_ORDER_BAND = (0.9, 1.1)
AB_ORDER_MIN = 1.0
AB_CI95_MIN = 1.05
AB_P95_MAX = 1.05
IDLE = ("active", "waiting", "pinned", "committed", "inflight")
COUNTERS = ("hits", "terminals", "cancelled", "stale")
JSON_HEADERS = {"Content-Type": "application/json"}
EXPECTED_ERRORS = (OSError, HTTPException, ValueError)


@dataclass(frozen=True)
class Query:
    suffix: str
    token: int | None
    body: bytes
    sha256: str
    prompt_size: int = PREFIX_TOKENS + 1
    cached: int = PREFIX_TOKENS
    answer: str | None = None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode_completion_request(prompt, output_tokens):
    payload = {**PAYLOAD, "max_tokens": output_tokens, "prompt": prompt}
    body = json.dumps(payload, separators=(",", ":")).encode("ascii")
    return body, hashlib.sha256(body).hexdigest()


def model_json_hashes(model):
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in sorted(model.glob("*.json"))}


def trial_plan(mode):
    aa, ab, requests = PLANS[mode]
    schedule = []
    for phase, other, count in (("aa", "repeat", aa), ("ab", "candidate", ab)):
        orders = order_for(f"native-warm-v1:{mode}:{phase}", ("base", other), count)
        for index, order in enumerate(orders):
            schedule.append({"pair": f"{phase}-{index:02d}", "phase": phase, "order": order})
    return schedule, requests


def workload(tokenizer, mode, pair, count, output_tokens=1):
    rng = random.Random(f"native-warm-v1:{mode}:{pair}")
    heading = f"Warehouse inventory notes for the {mode} audit, batch {pair}.\n"
    ending = (
        "\nShelf labels and contents\n"
        "Shelf 1: tape\nShelf 2: washers\nShelf 3: brackets\nShelf 4: cables\nShelf "
    )

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    # Whole inventory lines establish context. The tracking number fills the
    # remaining token budget while leaving the shelf-label cue intact.
    for _ in range(PREFIX_TOKENS):
        next_heading = heading + rng.choice(NOTES) + "\n"
        if len(encode(next_heading + "Tracking number: 1" + ending)) > PREFIX_TOKENS:
            break
        heading = next_heading
    digits = string.digits * ((PREFIX_TOKENS + 9) // 10)
    for length in range(1, PREFIX_TOKENS + 1):
        prefix_text = heading + "Tracking number: " + digits[:length] + ending
        prefix = encode(prefix_text)
        if len(prefix) == PREFIX_TOKENS:
            break
    else:
        raise ValueError(f"{pair}: tokenizer did not produce a {PREFIX_TOKENS}-token prefix")

    queries = []
    for digit in string.digits:
        suffix = encode(digit)
        require(len(suffix) == 1, f"{pair}: expected one token for {digit!r}")
        prompt = prefix + suffix
        require(encode(prefix_text + digit) == prompt, f"{pair}: unstable suffix {digit!r}")
        body, sha = encode_completion_request(prompt, output_tokens)
        queries.append(Query(digit, suffix[0], body, sha))
    require(len({query.token for query in queries}) == len(queries), f"{pair}: duplicate suffix IDs")
    rng.shuffle(queries)
    sequence = [queries[index % len(queries)] for index in range(WARMUP_REQUESTS + count)]
    return {
        "pair": pair,
        "prefix_text": prefix_text,
        "prefix_token_ids": prefix,
        "requests": [
            {"suffix": query.suffix, "suffix_token_id": query.token, "sha256": query.sha256}
            for query in sequence
        ],
    }, sequence


def extraction(tokenizer, mode, pair, count, output_tokens):
    """A synthetic, few-shot support inbox with an independent answer key."""
    require(output_tokens == 8, "order numbers require eight generated digits")
    rng = random.Random(f"support-v1:{mode}:{pair}")
    products = ("reading lamp", "camera bag", "blue jacket", "monitor", "train set", "desk fan",
                "guitar case", "kettle", "keyboard", "camp stove", "bike lock", "tent")
    issues = (
        "I bought a {item} last week. Can I change the delivery address on order #{number}?",
        "Order #{number} arrived today. The {item} is damaged. Please send a return label.",
        "Could I get a copy of the invoice for order #{number}? It was for a {item}.",
        "The {item} is missing from my package for order #{number}. Was it sent separately?",
        "Please cancel order #{number} for the {item} before it ships.",
        "I ordered a {item} and the tracking page still says pending. My order is #{number}.",
        "I returned the {item} from order #{number}. When should I expect my refund?",
        "Can you check if the {item} in order #{number} is covered by the extended warranty?",
    )
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def example(i, number):
        message = issues[i % len(issues)].format(item=rng.choice(products), number=number)
        return f"{i:04d}\nCustomer: {message}\nOrder number: #"

    total = WARMUP_REQUESTS + count
    numbers = rng.sample(range(10000000, 100000000), len(issues) + total)
    context = (f"Inbox {mode} {pair}\n"
               "Extract the eight digits of the customer's order number from each ticket.\n\nTicket ")
    for i in range(len(issues)):
        context += example(i, numbers[i]) + str(numbers[i]) + "\n\nTicket "
    # Distinguish records inside the first partly shared page. This avoids
    # depending on the eviction order of older messages in a full cache.
    if len(encode(context)) % 16 == 15:
        context = "New " + context
    prefix = encode(context)
    shared = len(prefix) // 16 * 16
    sequence = []
    used = set()
    records = []
    ticket_ids = list(range(total))
    rng.shuffle(ticket_ids)
    for i, ticket in enumerate(ticket_ids):
        answer = str(numbers[len(issues) + i])
        suffix = example((ticket + 10) * 100 + i, answer)
        prompt = encode(context + suffix)
        require(prompt[:len(prefix)] == prefix and len(prompt) <= 1024, "invalid ticket prefix")
        require(len(encode(answer)) == 8, "answer must be eight tokens")
        key = tuple(prompt[shared:shared + 16])
        require(key not in used, "ticket shares an unexpected page")
        used.add(key)
        body, sha = encode_completion_request(prompt, output_tokens)
        sequence.append(Query(suffix, None, body, sha, len(prompt), shared, answer))
        records.append({"suffix": suffix, "answer": answer, "sha256": sha, "tokens": len(prompt)})
    return {"pair": pair, "prefix_text": context, "prefix_token_ids": prefix,
            "cached": shared, "requests": records}, sequence


def take_metrics(connection):
    connection.request("GET", "/metrics")
    with connection.getresponse() as response:
        body = response.read()
        require(response.status == 200, f"metrics HTTP {response.status}: {body[:512]!r}")
    stats = json.loads(body)
    require(isinstance(stats, dict), f"expected a metrics object, got {stats!r}")
    for key in (*IDLE, *COUNTERS):
        value = stats.get(key)
        require(type(value) is int and value >= 0, f"invalid metrics field {key}: {value!r}")
    require(all(stats[key] == 0 for key in IDLE), f"scheduler did not drain: {stats}")
    return stats


def check_counters(before, after, arm, prime, shared=PREFIX_TOKENS):
    candidate = arm == "candidate"
    hits = after["hits"] - before["hits"]
    expected = None if candidate and prime else shared if candidate else 0
    if expected is None:
        require(0 <= hits <= shared, f"prime has invalid Rattle hit delta {hits}")
    else:
        require(hits == expected, f"expected {expected} Rattle hit tokens, got {hits}")
    terminals = after["terminals"] - before["terminals"]
    require(terminals == int(candidate), f"expected {int(candidate)} Rattle terminals, got {terminals}")
    for key in ("cancelled", "stale"):
        require(after[key] == before[key], f"unexpected Rattle {key} delta")


def check_completion(response, arm, prime, output_tokens=1, *, shared=PREFIX_TOKENS, prompt_size=PREFIX_TOKENS + 1):
    require(isinstance(response, dict) and not response.get("error"), f"invalid response: {response!r}")
    require(response.get("model") == PAYLOAD["model"], f"unexpected model {response.get('model')!r}")
    choices = response.get("choices")
    require(isinstance(choices, list) and len(choices) == 1, f"expected one choice, got {choices!r}")
    choice = choices[0]
    require(isinstance(choice, dict) and type(choice.get("index")) is int and choice["index"] == 0,
            f"unexpected choice {choice!r}")
    require(choice.get("finish_reason") == "length", f"expected length finish, got {choice!r}")
    text = choice.get("text")
    require(isinstance(text, str) and text.strip(), f"expected visible completion text, got {text!r}")

    usage = response.get("usage")
    require(isinstance(usage, dict), f"missing usage: {usage!r}")
    for key, count in (("prompt_tokens", prompt_size), ("completion_tokens", output_tokens)):
        require(type(usage.get(key)) is int and usage[key] == count, f"expected {key}={count}, got {usage}")
    details = usage.get("prompt_tokens_details")
    require(details is None or isinstance(details, dict), f"invalid prompt token details {details!r}")
    cached = details.get("cached_tokens") if details else None
    if arm != "candidate" and not prime:
        require(cached is not None, "missing SGLang cache report")
    if arm != "candidate" and cached is not None:
        require(type(cached) is int and 0 <= cached <= shared, f"invalid cached_tokens {cached!r}")
        require(prime or cached == shared, f"expected {shared} SGLang cache hits, got {cached}")
    return text, cached


def completion(connection, query, trace, epoch_ns):
    socket = connection.sock
    start = time.perf_counter_ns()
    trace["start_ns"] = start - epoch_ns
    trace["start_s"] = trace["start_ns"] / 1e9
    try:
        connection.request("POST", "/v1/completions", body=query.body, headers=JSON_HEADERS)
        with connection.getresponse() as response:
            trace["http_status"] = response.status
            body = response.read()
    finally:
        trace["http_elapsed_ns"] = time.perf_counter_ns() - start
    if response.status != 200:
        raise ValueError(f"completion HTTP {response.status}: {body[:512]!r}")
    try:
        trace["response"] = json.loads(body)
    except ValueError:
        trace["response_excerpt"] = body[:512].decode("utf-8", errors="replace")
        raise
    trace["connection_reused"] = socket is not None and socket is connection.sock
    require(connection.sock is not None, "completion endpoint closed its persistent connection")
    require(socket is None or trace["connection_reused"], "completion connection was replaced")
    return trace["response"]


def flush_cache(connection, result):
    connection.request("POST", "/flush_cache?timeout=3")
    with connection.getresponse() as response:
        result["flush_status"] = response.status
        response.read()
        require(response.status == 200, "A/A cache flush failed")


def trial(clients, plan, name, sequence, epoch_ns, output_tokens):
    connection = clients["candidate" if name == "candidate" else "base"]
    # Two intervening arms can exceed the other server's idle timeout.
    # Establish the next connection during the untimed prime on both sides.
    connection.close()
    monitor = clients["metrics"]
    tags = {"pair": plan["pair"], "phase": plan["phase"], "arm": name}
    result = {**tags, "arm_position": plan["order"].index(name)}
    traces = []
    seen = {}
    try:
        if sequence[0].answer is not None and plan["phase"] == "aa" and result["arm_position"] == 1:
            flush_cache(connection, result)
        before = take_metrics(monitor)
        result["metrics_before"] = before
        for index, query in enumerate(sequence):
            prime = index == 0
            timed = index >= WARMUP_REQUESTS
            trace = {
                **tags, "index": index, "stage": "timed" if timed else "prime" if prime else "warmup",
                "suffix": query.suffix, "prompt_sha256": query.sha256,
                "metrics_before": before,
            }
            traces.append(trace)
            response = completion(connection, query, trace, epoch_ns)
            after = take_metrics(monitor)
            trace["metrics_after"] = after
            text, cached = check_completion(response, name, prime, output_tokens,
                                            shared=query.cached, prompt_size=query.prompt_size)
            trace.update(text=text, cached_tokens=cached, rattle_hits=after["hits"] - before["hits"])
            if query.answer is not None:
                require(text == query.answer, f"order extraction mismatch at {index}, got {text!r}")
                if prime:
                    # SGLang omits prompt_tokens_details on cold requests.
                    reported = trace["rattle_hits"] if name == "candidate" else cached
                    require(reported in (None, 0), "unexpected prime reuse")
            check_counters(before, after, name, prime, query.cached)
            require(seen.setdefault(query.sha256, text) == text,
                    f"repeated prompt changed its output for suffix {query.suffix!r}")
            before = after
    except EXPECTED_ERRORS as error:
        result["error"] = f"{type(error).__name__}: {error}"
        if traces:
            traces[-1]["error"] = result["error"]
        return result, traces

    elapsed = [trace["http_elapsed_ns"] for trace in traces if trace["stage"] == "timed"]
    wall = sum(elapsed) / 1e9
    result.update(
        wall_http_s=wall,
        requests=len(elapsed),
        cache_report_requests=sum(
            trace["stage"] == "timed" and trace["cached_tokens"] is not None for trace in traces
        ),
        metrics_after=before,
        metrics={
            "requests_per_s": len(elapsed) / wall,
            "latency_p50_ms": statistics.median(elapsed) / 1e6,
            "latency_p95_ms": p95(elapsed) / 1e6,
        },
    )
    return result, traces


def summarize(mode, pairs, failures):
    aa_count, ab_count, _ = PLANS[mode]
    phases = {}
    for phase, other, planned in (("aa", "repeat", aa_count), ("ab", "candidate", ab_count)):
        cohort = [pair for pair in pairs if pair["phase"] == phase]
        phases[phase] = phase_summary(cohort, planned, other)
        by_order = {}
        for first in ("base", other):
            ratios = [pair["ratios"]["requests_per_s"] for pair in cohort if pair["order"][0] == first]
            by_order[first] = statistics.median(ratios) if ratios else None
        phases[phase]["requests_per_s_ratio_by_order"] = by_order

    complete = all(phase["completed_pairs"] == phase["planned_pairs"] for phase in phases.values())
    correct = complete and not failures and all(not pair["text_mismatch_ids"] for pair in pairs)
    gates = {}
    if correct:
        aa, ab = phases["aa"], phases["ab"]
        aa_rate = aa["effects"]["requests_per_s"]["median_ratio"]
        ab_interval = ab["effects"]["requests_per_s"]["median_ratio_ci95"]
        gates = {
            "aa_median_within_5_percent": AA_MEDIAN_BAND[0] <= aa_rate <= AA_MEDIAN_BAND[1],
            "aa_every_pair_within_20_percent": all(
                AA_PAIR_BAND[0] <= pair["ratios"]["requests_per_s"] <= AA_PAIR_BAND[1]
                for pair in pairs if pair["phase"] == "aa"
            ),
            "aa_each_order_median_within_10_percent": all(
                ratio is not None and AA_ORDER_BAND[0] <= ratio <= AA_ORDER_BAND[1]
                for ratio in aa["requests_per_s_ratio_by_order"].values()
            ),
            "ab_each_order_median_above_1": all(
                ratio is not None and ratio > AB_ORDER_MIN for ratio in ab["requests_per_s_ratio_by_order"].values()
            ),
            "ab_rate_ratio_ci95_lower_above_1_05": ab_interval is not None and ab_interval[0] > AB_CI95_MIN,
            "ab_p95_latency_median_regression_at_most_5_percent": (
                ab["effects"]["latency_p95_ms"]["median_ratio"] <= AB_P95_MAX
            ),
        }
    if not correct:
        decision = "validation_failed"
    elif mode == "confirm" and all(gates.values()):
        decision = "speedup"
    else:
        decision = "no_claim"
    return {
        "mode": mode, "decision": decision, "complete": complete, "correct": correct,
        "gates": gates, "failures": failures, "phases": phases, "pairs": pairs,
    }


def run(tokenizer, model, out, mode, ports=PORTS, *, output_tokens=1, tickets=False):
    schedule, count = trial_plan(mode)
    out.mkdir(parents=True)
    write_json(out / "manifest.json", {
        "mode": mode,
        "seed": f"native-warm-v1:{mode}",
        "schedule": schedule,
        "endpoints": {name: f"http://{HOST}:{port}" for name, port in ports.items()},
        "payload": {**PAYLOAD, "max_tokens": output_tokens},
        "concurrency": 1,
        "connection_scope": "arm",
        "workload": "support-v1" if tickets else "shelf-v1",
        "prompt_tokens": None if tickets else PREFIX_TOKENS + 1,
        "shared_prefix_tokens": None if tickets else PREFIX_TOKENS,
        "warmup_requests_per_arm": WARMUP_REQUESTS,
        "timed_requests_per_arm": count,
        "primary": "requests_per_s",
        "confirmation_gates": {
            "aa_median_band_inclusive": AA_MEDIAN_BAND,
            "aa_pair_band_inclusive": AA_PAIR_BAND,
            "aa_order_median_band_inclusive": AA_ORDER_BAND,
            "ab_order_median_strict_min": AB_ORDER_MIN,
            "ab_ci95_lower_strict_min": AB_CI95_MIN,
            "ab_median_p95_inclusive_max": AB_P95_MAX,
        },
        "wall_http_s": "Sum of nonoverlapping POST durations through complete response body; "
                       "metrics probes, validation, and warmup are outside these intervals.",
        "cache_control": "Unique inbox per pair, flush between A/A arms." if tickets else "Each pair has its own prefix. Both arms prime and warm its same requests; "
                         "there is no reset. Rattle metrics are sampled after every POST on both arms.",
        "model_dir": str(model),
        "model_json_sha256": model_json_hashes(model),
        "client": {"platform": platform.platform(), "python": sys.version},
    })
    pairs = []
    failures = []
    epoch_ns = time.perf_counter_ns()
    try:
        generate = extraction if tickets else workload
        workloads = [generate(tokenizer, mode, plan["pair"], count, output_tokens) for plan in schedule]
        if tickets:
            roots = {tuple(record["prefix_token_ids"][:16]) for record, _ in workloads}
            require(len(roots) == len(schedule), "inboxes share a cache root")
        append_jsonl(out / "workload.jsonl", [record for record, _ in workloads])
    except ValueError as error:
        failures.append({"stage": "workload", "error": str(error)})

    if not failures:
        with ExitStack() as stack:
            clients = {
                name: stack.enter_context(closing(HTTPConnection(HOST, port, timeout=90)))
                for name, port in ports.items()
            }
            for plan, (_, sequence) in zip(schedule, workloads, strict=True):
                responses = {}
                trials = {}
                for name in plan["order"]:
                    result, traces = trial(clients, plan, name, sequence, epoch_ns, output_tokens)
                    append_jsonl(out / "requests.jsonl", traces)
                    append_jsonl(out / "trials.jsonl", [result])
                    if "error" in result:
                        failures.append({"pair": plan["pair"], "arm": name, "error": result["error"]})
                        break
                    responses[name] = traces
                    trials[name] = result["metrics"]
                if failures:
                    break

                other = "repeat" if plan["phase"] == "aa" else "candidate"
                mismatches = [
                    base["index"]
                    for base, alternative in zip(responses["base"], responses[other], strict=True)
                    if base["text"] != alternative["text"]
                ]
                ratios = {key: trials[other][key] / value for key, value in trials["base"].items()}
                pair = {**plan, "metrics": trials, "ratios": ratios, "text_mismatch_ids": mismatches}
                pairs.append(pair)
                print(f"{plan['pair']} {plan['order']}: {ratios['requests_per_s']:.3f}x", flush=True)
                if mismatches:
                    failures.append({"pair": plan["pair"], "error": "rendered text mismatch", "index": mismatches})
                    break

    summary = summarize(mode, pairs, failures)
    write_json(out / "summary.json", summary)
    for failure in failures:
        print(json.dumps(failure), file=sys.stderr, flush=True)
    print(f"{summary['decision']}: {out}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local shared Qwen3-0.6B model directory")
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    parser.add_argument("--tickets", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="Run the descriptive pilot schedule")
    parser.add_argument("--output-tokens", type=int, choices=(1, 8), default=1)
    args = parser.parse_args()
    if not args.model.is_dir() or args.out.exists():
        parser.error("--model must be an existing directory and --out must be new")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    summary = run(tokenizer, args.model, args.out, "pilot" if args.pilot else "confirm",
                  output_tokens=args.output_tokens, tickets=args.tickets)
    return 0 if summary["correct"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
