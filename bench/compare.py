"""Run a paired, fixed-concurrency streaming completion comparison."""

import argparse
import asyncio
import hashlib
import json
import math
import platform
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import aiohttp


@dataclass(frozen=True)
class Prompt:
    id: int
    family: str | None
    text: str
    tokens: int


NOTES = (
    "The north cabinet holds a roll of tape and a bag of spare washers.",
    "The relay board arrived on Tuesday with two leads in the carton.",
    "Use the shallow tray for brackets and the blue bin for cables.",
    "Keep one printed packing list by the test bench for each shipment.",
    "The afternoon crew counted the stock and marked the empty shelves.",
    "A replacement panel is on order from the supplier across town.",
    "The spare meter is set to record measurements every five minutes.",
    "The parcel for building six is waiting by the west service door.",
)


def workload(tokenizer, seed, count, prompt_tokens):
    rng = random.Random(seed)

    def prefix():
        text = f"{rng.getrandbits(96):024x}\nWarehouse inventory notes.\n"
        while len(tokenizer.encode(text, add_special_tokens=False)) < prompt_tokens - 32:
            text += rng.choice(NOTES) + "\n"
        return text

    families = {"shared-0": prefix(), "shared-1": prefix()}
    prompts = []
    for i in range(count):
        family = f"shared-{i % 4 // 2}" if i % 2 == 0 else None
        text = families[family] if family else prefix()
        text += (
            f"\nInventory ticket {i:04d}. Continue the list of item codes.\n"
            "Item 1: rack-34\nItem 2: rack-08\nItem 3:"
        )
        prompts.append(Prompt(i, family, text, len(tokenizer.encode(text, add_special_tokens=False))))
    return prompts


async def sse_data(body):
    data = []
    async for line in body:
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            data.append(line[5:].removeprefix(b" "))
        elif not line and data:
            yield b"\n".join(data)
            data.clear()
    if data:
        raise ValueError("incomplete SSE event")


async def completion(session, endpoint, payload, prompt, epoch):
    start = time.perf_counter()
    trace = {"id": prompt.id, "start_s": start - epoch}
    text_parts = []
    text_events = []
    usage = None
    terminal = None
    done = None
    try:
        async with session.post(
            endpoint + "/v1/completions",
            json={**payload, "prompt": prompt.text},
            allow_redirects=False,
        ) as response:
            if response.status != 200 or response.content_type != "text/event-stream":
                body = await response.content.read(256)
                raise ValueError(f"expected SSE HTTP 200, got {response.status}: {body!r}")

            async for data in sse_data(response.content):
                now = time.perf_counter() - start
                if done is not None:
                    raise ValueError("SSE data after [DONE]")
                if data == b"[DONE]":
                    done = now
                    continue
                event = json.loads(data)
                if event.get("error"):
                    raise ValueError(f"SSE error: {event['error']}")
                if event.get("id") is not None:
                    trace.setdefault("server_id", event["id"])
                if event.get("usage") is not None:
                    usage = event["usage"]
                choices = event["choices"]
                if not choices:
                    continue
                if len(choices) != 1 or choices[0].get("index") != 0 or terminal is not None:
                    raise ValueError("unexpected choice or choice after finish")
                choice = choices[0]
                delta = choice["text"]
                if not isinstance(delta, str):
                    raise ValueError("completion delta is not text")
                if delta:
                    text_parts.append(delta)
                    text_events.append(now)
                if choice.get("finish_reason") is not None:
                    terminal = now, choice["finish_reason"]

        if done is None or terminal is None or terminal[1] != "length":
            raise ValueError(f"incomplete generation: finish={terminal}, done={done}")
        if (
            usage is None
            or usage.get("prompt_tokens") != prompt.tokens
            or usage.get("completion_tokens") != payload["max_tokens"]
        ):
            raise ValueError(
                f"expected usage of {prompt.tokens} prompt and {payload['max_tokens']} "
                f"completion tokens, got {usage}"
            )
        if len(text_events) < 2 or terminal[0] <= text_events[0]:
            raise ValueError("need temporally distinct visible SSE deltas for streaming latency")
    except (
        aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError, KeyError, TypeError, AttributeError,
    ) as exc:
        trace["error"] = f"{type(exc).__name__}: {exc}"
    else:
        trace["ttft_s"] = text_events[0]
        trace["tpot_s"] = (terminal[0] - text_events[0]) / (usage["completion_tokens"] - 1)

    trace.update(
        end_s=time.perf_counter() - epoch,
        text="".join(text_parts),
        text_events_s=text_events,
        finish=terminal,
        done_s=done,
        usage=usage,
    )
    return trace


async def batch(session, endpoint, payload, prompts, concurrency):
    queue = iter(prompts)
    traces = []
    peak = active = 0

    async def worker():
        nonlocal peak, active
        for prompt in queue:
            active += 1
            peak = max(peak, active)
            traces.append(await completion(session, endpoint, payload, prompt, epoch))
            active -= 1

    epoch = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - epoch
    return sorted(traces, key=lambda trace: trace["id"]), wall, peak


def p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def metrics(traces, wall):
    ttft = [trace["ttft_s"] * 1000 for trace in traces]
    tpot = [trace["tpot_s"] * 1000 for trace in traces]
    return {
        "output_tokens_per_s": sum(trace["usage"]["completion_tokens"] for trace in traces) / wall,
        "ttft_p50_ms": statistics.median(ttft),
        "ttft_p95_ms": p95(ttft),
        "tpot_p50_ms": statistics.median(tpot),
        "tpot_p95_ms": p95(tpot),
    }


def order_for(seed, arms, count):
    rng = random.Random(seed)
    orders = [arms, arms[::-1]] * (count // 2)
    if count % 2:
        orders.append(rng.choice([arms, arms[::-1]]))
    rng.shuffle(orders)
    return orders


def effect(ratios):
    values = sorted(ratios)
    count = len(values)
    interval = None
    tail = 0
    # Invert the exact two-sided sign test for the median paired ratio.
    for trim in range(count // 2):
        tail += math.comb(count, trim)
        if 40 * tail > 2**count:
            break
        interval = [values[trim], values[-trim - 1]]
    return {"median_ratio": statistics.median(values), "median_ratio_ci95": interval}


def write_json(file, value):
    file.write_text(json.dumps(value, indent=2) + "\n")


def append_jsonl(file, values):
    with file.open("a") as stream:
        for value in values:
            stream.write(json.dumps(value) + "\n")


async def arm(session, endpoint, payload, warmup, prompts, concurrency):
    warm_payload = {**payload, "max_tokens": min(8, payload["max_tokens"])}
    warm, _, peak = await batch(session, endpoint, warm_payload, warmup, concurrency)
    result = {"warmup_requests": len(warm), "warmup_peak_in_flight": peak}
    if any("error" in trace for trace in warm) or peak != concurrency:
        result["error"] = "warmup failed"
        return result, warm, []

    try:
        async with session.post(
            endpoint + "/flush_cache?timeout=3", allow_redirects=False,
        ) as response:
            result["flush"] = {"status": response.status, "body": await response.text()}
        if result["flush"]["status"] != 200:
            raise ValueError("flush_cache did not return HTTP 200")
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as exc:
        result["error"] = f"cache reset failed: {type(exc).__name__}: {exc}"
        return result, warm, []

    traces, wall, peak = await batch(session, endpoint, payload, prompts, concurrency)
    valid = sum("error" not in trace for trace in traces)
    result.update(wall_s=wall, peak_in_flight=peak, valid_requests=valid, requests=len(prompts))
    if valid != len(prompts) or peak != concurrency:
        result["error"] = "request or concurrency check failed"
    else:
        result["metrics"] = metrics(traces, wall)
    return result, warm, traces


def phase_summary(pairs, planned, alternative):
    effects = {}
    if pairs:
        for key in pairs[0]["ratios"]:
            effects[key] = {
                **effect([pair["ratios"][key] for pair in pairs]),
                "base_median": statistics.median(pair["metrics"]["base"][key] for pair in pairs),
                "other_median": statistics.median(pair["metrics"][alternative][key] for pair in pairs),
            }
    return {
        "planned_pairs": planned,
        "completed_pairs": len(pairs),
        "text_match_pairs": sum(not pair["text_mismatch_ids"] for pair in pairs),
        "effects": effects,
    }


async def compare(args, tokenizer):
    out = args.out
    out.mkdir(parents=True)
    endpoints = {"base": args.base, "repeat": args.base, "candidate": args.candidate}
    payload = {
        "model": args.model_name or args.model.name,
        "max_tokens": args.output_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    phases = [("aa", "repeat", args.aa_pairs), ("ab", "candidate", args.pairs)]
    schedule = []
    for phase, alternative, count in phases:
        for index, order in enumerate(order_for(f"{args.seed}:{phase}", ("base", alternative), count)):
            schedule.append({"pair": f"{phase}-{index:02d}", "phase": phase, "order": order})

    write_json(out / "manifest.json", {
        "args": vars(args) | {"model": str(args.model), "out": str(out)},
        "endpoints": endpoints,
        "payload": payload,
        "schedule": schedule,
        "client": {"platform": platform.platform(), "python": sys.version, "aiohttp": aiohttp.__version__},
        "model_json_sha256": {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(args.model.glob("*.json"))
        },
    })

    pairs = []
    failures = []
    timeout = aiohttp.ClientTimeout(total=args.timeout_s)
    connector = aiohttp.TCPConnector(limit=args.concurrency, limit_per_host=args.concurrency)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        for plan in schedule:
            pair = plan["pair"]
            prompts = workload(tokenizer, f"{args.seed}:{pair}", args.requests, args.prompt_tokens)
            # A second wave exercises hits that are absent from a cold first batch.
            warmup = workload(tokenizer, f"{args.seed}:warm:{pair}", 2 * args.concurrency, args.prompt_tokens)
            append_jsonl(out / "workload.jsonl", [
                {"pair": pair, "stage": stage, **asdict(prompt)}
                for stage, records in [("warmup", warmup), ("timed", prompts)]
                for prompt in records
            ])
            trials = {}
            responses = {}
            for name in plan["order"]:
                result, warm, traces = await arm(
                    session, endpoints[name], payload, warmup, prompts, args.concurrency,
                )
                if name == "candidate" and "error" not in result:
                    async with session.get(args.candidate + "/metrics") as response:
                        response.raise_for_status()
                        result["server"] = await response.json()
                    pool = result["server"]["driver"]
                    if any(pool[k] for k in ("pinned", "waiting", "active", "committed")):
                        result["error"] = "scheduler did not drain"
                    elif args.requests > args.concurrency and pool["hits"] == 0:
                        result["error"] = "prefix reuse was not observed"
                tags = {"pair": pair, "arm": name}
                append_jsonl(out / "requests.jsonl", [
                    {**tags, "stage": stage, **trace}
                    for stage, records in [("warmup", warm), ("timed", traces)]
                    for trace in records
                ])
                append_jsonl(out / "trials.jsonl", [{**tags, **result}])
                if "error" in result:
                    failures.append({**tags, "error": result["error"]})
                    print(f"{pair} {name}: {result['error']}", file=sys.stderr, flush=True)
                    break
                trials[name] = result["metrics"]
                responses[name] = traces
            if failures:
                break

            alternative = "repeat" if plan["phase"] == "aa" else "candidate"
            mismatches = [
                base["id"]
                for base, other in zip(responses["base"], responses[alternative], strict=True)
                if base["text"] != other["text"]
            ]
            pairs.append({
                **plan,
                "metrics": trials,
                "ratios": {key: trials[alternative][key] / value for key, value in trials["base"].items()},
                "text_mismatch_ids": mismatches,
            })
            print(f"{pair} complete ({len(mismatches)} text mismatches)", flush=True)
            if plan["phase"] == "aa" and mismatches:
                break

    complete = len(pairs) == len(schedule)
    text_matches = complete and all(not pair["text_mismatch_ids"] for pair in pairs)
    summary = {
        "mode": args.mode,
        "complete": complete,
        "text_matches": text_matches,
        "failures": failures,
        "pairs": pairs,
        "phases": {
            phase: phase_summary([pair for pair in pairs if pair["phase"] == phase], planned, alternative)
            for phase, alternative, planned in phases
        },
    }
    write_json(out / "summary.json", summary)
    print(f"Results written to {out}", flush=True)
    return 0 if text_matches else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--model", type=Path, required=True, help="Local shared model directory")
    parser.add_argument("--model-name", help="Shared served name, defaults to model directory name")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--mode", choices=["smoke", "confirm"], default="smoke")
    parser.add_argument("--aa-pairs", type=int)
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--requests", type=int)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--prompt-tokens", type=int, help="Approximate prompt length")
    parser.add_argument("--output-tokens", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-s", type=float, default=30)
    args = parser.parse_args()
    for key, smoke, confirm in [
        ("aa_pairs", 1, 8), ("pairs", 2, 12), ("requests", 16, 32),
        ("prompt_tokens", 256, 512), ("output_tokens", 16, 32),
    ]:
        if getattr(args, key) is None:
            setattr(args, key, smoke if args.mode == "smoke" else confirm)
    args.base = args.base.rstrip("/")
    args.candidate = args.candidate.rstrip("/")
    if args.base == args.candidate:
        parser.error("use distinct base and candidate endpoints; the runner schedules A/A itself")
    if args.aa_pairs < 1 or args.pairs < 1:
        parser.error("A/A and A/B each require at least one pair")
    if args.mode == "confirm" and any(n < 6 or n % 2 for n in [args.aa_pairs, args.pairs]):
        parser.error("confirm requires even A/A and A/B pair counts of at least six")
    if args.requests < 8 or not 1 <= args.concurrency <= args.requests:
        parser.error("use at least eight requests and concurrency between one and the request count")
    if args.prompt_tokens < 64 or args.output_tokens < 2 or not 0 < args.timeout_s < math.inf:
        parser.error("use at least 64 prompt tokens, two output tokens, and a finite positive timeout")
    if not args.model.is_dir() or args.out.exists():
        parser.error("--model must be an existing directory and --out must be new")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    return asyncio.run(compare(args, tokenizer))


if __name__ == "__main__":
    raise SystemExit(main())
