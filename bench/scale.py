"""Descriptive matched HTTP pilot over client concurrency and completion length."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import random
import statistics
from threading import Barrier, BrokenBarrierError
import time

from bench.compare import append_jsonl, order_for, p95, write_json
from bench.native import (
    EXPECTED_ERRORS, HOST, PAYLOAD, PLANS, PORTS, Query, WARMUP_REQUESTS,
    check_completion, completion, require, summarize, take_metrics,
)


CELLS = ((1, 16), (4, 16), (1, 32), (4, 32))
SEED = "mail-cleanup-v1"
ROW_CHUNK = 128
CONTROL_PAIRS, COMPARISON_PAIRS, TIMED = PLANS["pilot"]
MESSAGES = (
    "The {item} from order #{order} arrived this morning with a cracked handle. "
    "I have attached a photo of the box and the damage. Can you send a replacement "
    "before Friday or should I take it to a local shop?",
    "Could you change the delivery address for order #{order}? I bought a {item} "
    "for my brother and accidentally selected my own address at checkout. We live "
    "in the same town so I hope the shipping cost will stay the same.",
    "I sent the {item} back last week under order #{order}. The tracking page says "
    "you received the parcel on Tuesday but I have not heard anything since then. "
    "Could you check when my refund will reach the card I paid with?",
    "I need a copy of the invoice for order #{order} for a {item}. My company "
    "requires the billing address and tax amount on separate lines. Would you mind "
    "sending a revised copy to this email address when you get a chance?",
    "There was no {item} in the box for order #{order}. I received the other "
    "two items and the packing slip lists all three. Can you check whether "
    "another package is on its way and send me the tracking link?",
)
PRODUCTS = ("camera case", "travel mug", "desk lamp", "tool kit", "lunch box")


def batch_budget(smoke):
    # SGLang shares one prefill budget across the batch. Every measured
    # suffix fits a single Rattle row after priming the shared prefix.
    return ROW_CHUNK * (1 if smoke else max(c for c, _ in CELLS))


def schedule(smoke):
    plans = []
    for clients, tokens in CELLS[:1] if smoke else CELLS:
        cell = f"c{clients}-o{tokens}"
        for phase, other, count in (("aa", "repeat", CONTROL_PAIRS), ("ab", "candidate", COMPARISON_PAIRS)):
            orders = order_for(f"{SEED}:{cell}:{phase}", ("base", other), count)
            for i, order in enumerate(orders):
                plans.append(dict(cell=cell, pair=f"{cell}-{phase}-{i}", phase=phase,
                                  order=order, clients=clients, output_tokens=tokens))
    return plans


def workload(tokenizer, mailbox, plan):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def ticket(number, message):
        return (f"{number}\nEmail:\n{message}\n> Thank you for contacting our support team.\n"
                "Clean message:\n")

    context = (f"Inbox {mailbox}\nRemove the quoted history from each email. "
               "Copy the customer's message exactly.\n\nTicket ")
    for i, message in enumerate((
        "My new printer is missing its power cord. Can you send me one this week?",
        "Could you check the status of order #71023486? I have not received a shipping notice yet.",
        "I received two identical boxes on Monday. How do I return the extra one without paying for shipping?",
        "Please cancel order #24019873 before it leaves the warehouse. I ordered the wrong size by mistake.",
    )):
        context += ticket(1000 + i, message) + message + "\n\nTicket "

    # Keep two distinct ticket digits on the first partly shared page.
    for label in ("", "New ", "Customer service "):
        prefix = encode(label + context)
        if len(prefix) % 16 <= 14:
            context = label + context
            break
    else:
        raise ValueError("cannot fit distinct ticket digits on the first suffix page")
    shared = len(prefix) // 16 * 16
    budget = plan["output_tokens"]
    requests = []
    queries = []
    pages = set()
    rng = random.Random(SEED)
    orders = rng.sample(range(10000000, 100000000), 1 + WARMUP_REQUESTS + TIMED)
    for i, order in enumerate(orders):
        item = PRODUCTS[(i // len(MESSAGES) + i) % len(PRODUCTS)]
        message = MESSAGES[i % len(MESSAGES)].format(item=item, order=order)
        suffix = ticket((10 + i) * 100, message)
        prompt = encode(context + suffix)
        require(prompt[:len(prefix)] == prefix and len(prompt) <= 1024, "invalid mailbox prefix or length")
        require(0 < len(prompt) - shared <= ROW_CHUNK, "warm suffix exceeds one prefill chunk")
        page = tuple(prompt[shared:shared + 16])
        require(page not in pages, f"ticket {i} shares a page at prefix length {len(prefix)}")
        pages.add(page)
        answer_ids = encode(message)[:budget]
        answer = tokenizer.decode(answer_ids, clean_up_tokenization_spaces=False)
        require(len(answer_ids) == budget and message.startswith(answer), "invalid clean-message answer key")
        body = json.dumps({**PAYLOAD, "max_tokens": budget, "prompt": prompt}, separators=(",", ":")).encode()
        sha = hashlib.sha256(body).hexdigest()
        queries.append(Query(suffix, None, body, sha, len(prompt), shared, answer))
        requests.append(dict(suffix=suffix, answer=answer, answer_ids=answer_ids, sha256=sha,
                             suffix_ids=prompt[len(prefix):], tokens=len(prompt)))
    require(len({query.answer for query in queries}) == len(queries), "duplicate expected continuation")
    return dict(pair=plan["pair"], prefix_text=context, prefix_token_ids=prefix,
                cached=shared, requests=requests), queries


def counters(before, after, arm, count, hits):
    candidate = arm == "candidate"
    for key, expected in (("hits", hits), ("terminals", count), ("cancelled", 0), ("stale", 0)):
        delta = after[key] - before[key]
        target = expected if candidate else 0
        require(delta == target, f"expected {target} Rattle {key}, got {delta}")


def timings(rows, clients, tokens):
    elapsed = [row["http_elapsed_ns"] for row in rows]
    starts = [row["start_ns"] for row in rows]
    ends = [start + duration for start, duration in zip(starts, elapsed, strict=True)]
    require(max(starts[:clients]) < min(ends[:clients]), "timed clients did not overlap")
    wall = (max(ends) - min(starts)) / 1e9
    return wall, dict(requests_per_s=len(rows) / wall, output_tokens_per_s=len(rows) * tokens / wall,
                      latency_p50_ms=statistics.median(elapsed) / 1e6, latency_p95_ms=p95(elapsed) / 1e6)


def trial(plan, arm, queries, epoch, ports):
    tags = dict(pair=plan["pair"], arm=arm, phase=plan["phase"])
    result = dict(**tags, arm_position=plan["order"].index(arm))
    traces = []
    port = ports["candidate" if arm == "candidate" else "base"]

    def stats():
        with closing(HTTPConnection(HOST, ports["metrics"], timeout=5)) as monitor:
            return take_metrics(monitor)

    def post_group(stage, group):
        start = len(traces)
        lanes = min(len(group), len(connections))
        rows = [dict(**tags, stage=stage, index=start + i, lane=i % lanes, prompt_sha256=q.sha256)
                for i, q in enumerate(group)]
        traces.extend(rows)
        barrier = Barrier(lanes, timeout=10)

        def send(lane):
            barrier.wait()
            for i in range(lane, len(group), lanes):
                completion(connections[lane], group[i], rows[i], epoch)

        # Each closed-loop lane owns one keep-alive socket and a fixed list
        # of requests. Accounting and answer checks follow the last POST.
        list(pool.map(send, range(lanes)))
        for row, query in zip(rows, group, strict=True):
            text, cached = check_completion(row["response"], arm, stage == "prime", plan["output_tokens"],
                                            shared=query.cached, prompt_size=query.prompt_size)
            row.update(text=text, cached_tokens=cached, correct=text == query.answer)
            require(stage != "timed" or row["connection_reused"], "lost timed connection")
            require(stage != "prime" or cached in (None, 0), "unexpected prime cache hit")
        return rows

    try:
        with ExitStack() as stack:
            connections = [stack.enter_context(closing(HTTPConnection(HOST, port, timeout=30)))
                           for _ in range(plan["clients"])]
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=plan["clients"]))
            if plan["phase"] == "aa" and result["arm_position"] == 1:
                connections[0].request("POST", "/flush_cache?timeout=3")
                with connections[0].getresponse() as response:
                    result["flush_status"] = response.status
                    response.read()
                    require(response.status == 200, "A/A cache flush failed")
            before = result["metrics_before"] = stats()
            for stage, group in (("prime", queries[:1]), ("warmup", queries[1:1 + WARMUP_REQUESTS]),
                                 ("timed", queries[1 + WARMUP_REQUESTS:])):
                rows = post_group(stage, group)
                after = result[f"metrics_after_{stage}"] = stats()
                hits = 0 if stage == "prime" else sum(q.cached for q in group)
                counters(before, after, arm, len(group), hits)
                before = after
            result["wall_http_s"], result["metrics"] = timings(rows, plan["clients"], plan["output_tokens"])
            result["timed_correct"] = sum(row["correct"] for row in rows)
            result["incorrect_ids"] = [row["index"] for row in traces if not row["correct"]]
    except (*EXPECTED_ERRORS, BrokenBarrierError) as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result, traces


def run(tokenizer, model, out, ports=PORTS, *, smoke=False):
    out.mkdir(parents=True)
    plans = schedule(smoke)
    write_json(out / "manifest.json", dict(
        mode="pilot", smoke=smoke, workload=SEED, schedule=plans, model_dir=str(model),
        model_json_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(model.glob("*.json"))},
        endpoints={name: f"http://{HOST}:{port}" for name, port in ports.items()},
        payload={k: v for k, v in PAYLOAD.items() if k != "max_tokens"},
        prime_requests_per_arm=1, warmup_requests_per_arm=WARMUP_REQUESTS, timed_requests_per_arm=TIMED,
        rattle_prefill_per_row=ROW_CHUNK, sglang_prefill_per_batch=batch_budget(smoke),
        cache_control="Distinct pair roots, A/A flush, cold prime, then full shared pages only.",
        load="One persistent connection per client, strided request indices, closed loop.",
        wall_http_s="First timed POST start through last complete body, including client gaps.",
        acceptance="Descriptive only. Require every response to match the clean-message prefix and paired text.",
    ))
    failures = []
    pairs = []
    epoch = time.perf_counter_ns()
    try:
        workloads = [workload(tokenizer, 5000 + i, plan) for i, plan in enumerate(plans)]
        roots = {tuple(record["prefix_token_ids"][:16]) for record, _ in workloads}
        require(len(roots) == len(plans), "mailboxes share a cache root")
        append_jsonl(out / "workload.jsonl", [record for record, _ in workloads])
        for plan, (_, queries) in zip(plans, workloads, strict=True):
            trials = {}
            outputs = {}
            for arm in plan["order"]:
                result, traces = trial(plan, arm, queries, epoch, ports)
                append_jsonl(out / "requests.jsonl", traces)
                append_jsonl(out / "trials.jsonl", [result])
                require("error" not in result, f"{plan['pair']} {arm}: {result.get('error')}")
                trials[arm] = result["metrics"]
                outputs[arm] = [row["text"] for row in traces]
                if result["incorrect_ids"]:
                    failures.append(dict(pair=plan["pair"], arm=arm, error="incorrect clean message",
                                         index=result["incorrect_ids"]))
            other = "repeat" if plan["phase"] == "aa" else "candidate"
            mismatches = [i for i, text in enumerate(outputs["base"]) if text != outputs[other][i]]
            if mismatches:
                failures.append(dict(pair=plan["pair"], error="rendered text mismatch", index=mismatches))
            ratios = {key: trials[other][key] / value for key, value in trials["base"].items()}
            pairs.append(dict(**plan, metrics=trials, ratios=ratios, text_mismatch_ids=mismatches))
            print(plan["pair"], plan["order"], "mismatches", len(mismatches), flush=True)
    except ValueError as error:
        failures.append(dict(error=str(error)))

    # A single bad output invalidates the matrix. Never select a winning subset.
    complete = len(pairs) == len(plans)
    correct = complete and not failures
    cells = {}
    for cell in dict.fromkeys(plan["cell"] for plan in plans):
        cohort = [pair for pair in pairs if pair["cell"] == cell]
        cells[cell] = summarize("pilot", cohort, failures)
    summary = dict(mode="pilot", smoke=smoke, decision="no_claim" if correct else "validation_failed",
                   complete=complete, correct=correct, failures=failures, cells=cells)
    write_json(out / "summary.json", summary)
    print(summary["decision"], out, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="C1 and 16 tokens only")
    args = parser.parse_args()
    if not args.model.is_dir() or args.out.exists():
        parser.error("--model must exist and --out must be new")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    return 0 if run(tokenizer, args.model, args.out, smoke=args.smoke)["correct"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
