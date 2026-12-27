"""Workload text, paired statistics and result files for native HTTP comparisons."""

import json
import math
import random
import statistics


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


def p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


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


if __name__ == "__main__":
    raise SystemExit("The asyncio benchmark was retired. See docs/benchmark.md for native comparisons.")
