"""Compare warm CPU prefix lookups on SGLang and the checked Rattle binary."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from serving.driver import Driver


SGLANG_VERSION = "0.5.6.post2"
PAGE_SIZE = 16
PREFIX_TOKENS = 512
CACHED_TOKENS = 1024
PARTIAL_TOKENS = 768
FANOUTS = (1, 64)


def workload(seed, fanout, count):
    rng = random.Random(seed)
    common = rng.choices(range(300, 30_000), k=PREFIX_TOKENS)
    keys = [
        common + [30_000 + branch] + rng.choices(range(300, 30_000), k=CACHED_TOKENS - PREFIX_TOKENS - 1)
        for branch in range(fanout)
    ]

    def query(key, divergence):
        ids = key + [31_000]
        if divergence < CACHED_TOKENS:
            ids[divergence] = 31_000
        # A new request has its own Python integer objects, independent of cache keys.
        return [int(str(token)) for token in ids]

    cases = {
        "full": ([query(key, CACHED_TOKENS) for key in keys], CACHED_TOKENS),
        "partial": ([query(key, PARTIAL_TOKENS) for key in keys], PARTIAL_TOKENS),
        "miss": ([query(key, 0) for key in keys], 0),
    }
    order = list(cases)
    rng.shuffle(order)
    indices = []
    while len(indices) < count:
        indices.extend(rng.sample(range(fanout), fanout))
    return keys, cases, order, indices[:count]


def require_length(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: matched {actual} tokens, expected {expected}")


@contextmanager
def rattle(binary, pages, text=False):
    driver = Driver(str(binary), pages + 1, PAGE_SIZE, 1, CACHED_TOKENS)

    def match(tokens):
        if not text:
            return driver.lookup(tokens)
        matched, = driver._rpc("L " + " ".join(map(str, tokens)))
        return matched

    def populate(keys):
        for rid, key in enumerate(keys, start=1):
            if not driver.submit(rid, key, 1):
                raise ValueError(f"Rattle rejected cache seed {rid}")
            row, = driver.plan()
            expected_start = 0 if rid == 1 else PREFIX_TOKENS
            if (row.rid, row.start, row.tokens) != (rid, expected_start, key[expected_start:]):
                raise ValueError(f"Rattle planned different work for cache seed {rid}")
            event, = driver.complete([row], [31_000])
            if event.rid != rid or not event.finished or event.reason != "length":
                raise ValueError(f"Rattle did not retire cache seed {rid}: {event}")
        stats = driver.stats()
        if stats["cached"] != pages or stats["free"] != 1:
            raise ValueError(f"Rattle cache occupancy differs: {stats}")
        if any(stats[field] for field in ("active", "waiting", "pinned", "committed")):
            raise ValueError(f"Rattle did not return to idle: {stats}")

    try:
        yield match, populate
    finally:
        driver.close()


@contextmanager
def sglang(cache_type, key_type, pages):
    cache = cache_type.create_simulated(page_size=PAGE_SIZE)
    if cache.device.type != "cpu" or cache.page_size != PAGE_SIZE or cache.disable:
        raise ValueError("SGLang did not enable the requested CPU radix cache")

    def match(tokens):
        result = cache.match_prefix(key_type(tokens[:-1]))
        return result.device_indices.numel()

    def populate(keys):
        for index, key in enumerate(keys):
            shared = cache.insert(key_type(key))
            expected = 0 if index == 0 else PREFIX_TOKENS
            require_length(shared, expected, f"SGLang insertion {index}")
        require_length(cache.evictable_size(), pages * PAGE_SIZE, "SGLang occupancy")
        require_length(cache.protected_size(), 0, "SGLang protected tokens")

    yield match, populate


def measure(match, prompts, expected):
    start = time.perf_counter_ns()
    matches = [match(prompt) for prompt in prompts]
    elapsed = time.perf_counter_ns() - start
    for index, matched in enumerate(matches):
        require_length(matched, expected, f"timed lookup {index}")
    return elapsed


def trial(backend, keys, cases, order, indices):
    with backend as (match, populate):
        full, _ = cases["full"]
        require_length(match(full[0]), 0, "empty-cache control")
        populate(keys)
        for case, (prompts, expected) in cases.items():
            for prompt in prompts:
                require_length(match(prompt), expected, f"{case} warmup")

        batches = {}
        for case in order:
            prompts, expected = cases[case]
            inputs = [prompts[index] for index in indices]
            elapsed = measure(match, inputs, expected)
            batches[case] = {
                "lookups": len(inputs),
                "matched_tokens_per_lookup": expected,
                "elapsed_ns": elapsed,
                "ns_per_lookup": elapsed / len(inputs),
            }

        # Run after timing because this lookup can split an SGLang radix edge.
        require_length(match(keys[0]), CACHED_TOKENS - PAGE_SIZE, "last-token control")
    return batches


def phase_order(rng, alternative, count):
    order = [("base", alternative), (alternative, "base")] * (count // 2)
    rng.shuffle(order)
    return order


def median_effect(ratios):
    values = sorted(ratios)
    ci95 = None
    tail = 0
    for rank in range(len(values) // 2):
        tail += math.comb(len(values), rank)
        if 40 * tail > 2**len(values):
            break
        ci95 = [values[rank], values[-rank - 1]]
    return {"median_ratio": statistics.median(values), "median_ratio_ci95": ci95}


def write_json(file, data):
    file.write_text(json.dumps(data, indent=2) + "\n")


def summarize(pairs):
    if not pairs:
        return {}
    return {
        name: {
            "base_median_ns_per_lookup": statistics.median(pair["base"][name] for pair in pairs),
            "other_median_ns_per_lookup": statistics.median(pair["other"][name] for pair in pairs),
            **median_effect([pair["other"][name] / pair["base"][name] for pair in pairs]),
        }
        for name in pairs[0]["base"]
    }


def benchmark(args, radix_cache, torch):
    rng = random.Random(args.seed)
    phases = {"aa": ("repeat", 8 if args.confirm else 2), "ab": ("candidate", 12 if args.confirm else 2)}
    lookups = 512 if args.confirm else 128
    schedule = []
    for phase, (alternative, count) in phases.items():
        for index, order in enumerate(phase_order(rng, alternative, count)):
            schedule.append({
                "phase": phase,
                "pair": f"{phase}-{index:02d}",
                "order": order,
                "fanouts": rng.sample(FANOUTS, len(FANOUTS)),
                "fixture_seeds": {fanout: rng.getrandbits(64) for fanout in FANOUTS},
            })
    args.out.mkdir(parents=True)
    write_json(args.out / "manifest.json", {
        "confirm": args.confirm,
        "baseline": "text" if args.compare_text else "sglang",
        "seed": args.seed,
        "lookups_per_case": lookups,
        "page_size": PAGE_SIZE,
        "prompt_tokens": CACHED_TOKENS + 1,
        "cached_tokens_per_key": CACHED_TOKENS,
        "shared_prefix_tokens": PREFIX_TOKENS,
        "schedule": schedule,
        "binary": str(args.binary),
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "sglang": SGLANG_VERSION,
        "radix_source_sha256": hashlib.sha256(Path(radix_cache.__file__).read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "python": sys.version,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    })

    pairs = []
    failure = None
    with (args.out / "trials.jsonl").open("w") as log:
        for plan in schedule:
            fixtures = {}
            digests = {}
            for fanout in plan["fanouts"]:
                fixture = workload(plan["fixture_seeds"][fanout], fanout, lookups)
                fixtures[fanout] = fixture
                digests[fanout] = hashlib.sha256(json.dumps(fixture).encode()).hexdigest()

            arms = {}
            for name in plan["order"]:
                samples = {}
                total_ns = total_lookups = 0
                for fanout in plan["fanouts"]:
                    tokens = PREFIX_TOKENS + fanout * (CACHED_TOKENS - PREFIX_TOKENS)
                    pages = tokens // PAGE_SIZE
                    record = {
                        "pair": plan["pair"],
                        "arm": name,
                        "fanout": fanout,
                        "cached_pages": pages,
                        "workload_sha256": digests[fanout],
                        "case_order": fixtures[fanout][2],
                    }
                    if args.compare_text or name == "candidate":
                        backend = rattle(args.binary, pages, text=name != "candidate")
                    else:
                        backend = sglang(radix_cache.RadixCache, radix_cache.RadixKey, pages)
                    try:
                        batches = trial(backend, *fixtures[fanout])
                    except (AttributeError, OSError, RuntimeError, ValueError) as exc:
                        failure = {**record, "error": f"{type(exc).__name__}: {exc}"}
                        print(json.dumps(failure), file=sys.stderr, flush=True)
                        print(json.dumps(failure), file=log, flush=True)
                        break
                    print(json.dumps({**record, "cases": batches, "controls_passed": True}), file=log, flush=True)
                    for case, sample in batches.items():
                        samples[f"fanout_{fanout}/{case}"] = sample["ns_per_lookup"]
                        total_ns += sample["elapsed_ns"]
                        total_lookups += sample["lookups"]
                if failure:
                    break
                samples["all_cases"] = total_ns / total_lookups
                arms[name] = samples
            if failure:
                break

            other, _ = phases[plan["phase"]]
            pairs.append({**plan, "base": arms["base"], "other": arms[other]})
            print(f"{plan['pair']} complete", flush=True)

    summary = {"complete": failure is None, "failure": failure, "pairs": pairs, "phases": {}}
    for phase, (other, planned) in phases.items():
        phase_pairs = [pair for pair in pairs if pair["phase"] == phase]
        summary["phases"][phase] = {
            "other_arm": other,
            "planned_pairs": planned,
            "completed_pairs": len(phase_pairs),
            "effects": summarize(phase_pairs),
        }
    write_json(args.out / "summary.json", summary)
    return int(failure is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="Checked Rattle binary with the L command")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--confirm", action="store_true", help="Run the fresh confirmation schedule")
    parser.add_argument("--compare-text", action="store_true", help="Use the ASCII pipe as baseline")
    parser.add_argument("--seed", type=int, help="Fixture and order seed, defaults to 42 or 43 for confirmation")
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    if not args.binary.is_file() or not os.access(args.binary, os.X_OK) or args.out.exists():
        parser.error("--binary must be executable and --out must be new")
    if args.seed is None:
        args.seed = 43 if args.confirm else 42

    try:
        version = importlib.metadata.version("sglang")
    except importlib.metadata.PackageNotFoundError:
        parser.error(f"the official SGLang {SGLANG_VERSION} environment is required")
    if version != SGLANG_VERSION:
        parser.error(f"SGLang {SGLANG_VERSION} is required, found {version}")

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    from sglang.srt.mem_cache import radix_cache

    return benchmark(args, radix_cache, torch)


if __name__ == "__main__":
    raise SystemExit(main())
