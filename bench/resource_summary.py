"""Validate isolated ABBA measurements against the native-tickets workload."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from bench.engine_resources import delta

ARMS = ["base", "candidate", "candidate", "base"]
MEMORY = ("rss_mib", "pss_mib", "private_mib")
CPU = "cpu_ms_per_request"
GPU = "framebuffer_mib"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def controls(probe):
    before, idle, busy = (probe[k] for k in ("before", "idle", "busy"))
    sleep, burn = delta(before, idle, 1), delta(idle, busy, 1)
    tree = (probe["descendant_seen"] and sleep["valid"]["tree"] and burn["valid"]["tree"]
            and len(busy["processes"]) == 2)
    asleep, active = sleep[CPU], burn[CPU]
    # A completely idle process doesn't advance the counters.
    if tree and all(p[k] == q[k] for p, q in zip(before["processes"], idle["processes"], strict=True)
                    for k in ("utime", "stime")):
        asleep = 0
    valid = {CPU: tree and asleep is not None and asleep <= 50 and active is not None
             and 500 <= active <= 1000, GPU: True}
    changes = {}
    for key in MEMORY:
        growth = None
        if sleep[key] is not None and burn[key] is not None:
            growth = burn[key] - sleep[key]
        changes[key] = growth
        valid[key] = tree and growth is not None and 28 <= growth <= 38
    return dict(valid=valid, sleep_ms=asleep, burn_ms=active, touched_mib=changes)


def comparison(values, calibrated):
    if not calibrated or any(x is None or not math.isfinite(x) or x <= 0 for x in values):
        return dict(qualified=False, reason="calibration or samples failed")
    a, b, c, d = values
    stable = max(a, d) <= 1.10 * min(a, d) and max(b, c) <= 1.10 * min(b, c)
    return dict(qualified=stable and b <= .95 * a and c <= .95 * d, stable=stable,
                launch_medians=values, reductions=[1 - b / a, 1 - c / d],
                base=median((a, d)), candidate=median((b, c)))


def check_window(window, reference, arm):
    traces = window["traces"]
    require(window["requests"] == 64 and len(traces) == len(reference["requests"]) == 68,
            "wrong window size")
    for i, (trace, task) in enumerate(zip(traces, reference["requests"], strict=True)):
        require(trace["prompt_sha256"] == task["sha256"] and trace["answer"] == task["answer"],
                f"wrong input or answer at {i}")
        if arm == "base" and i:
            require(trace["cached"] == reference["cached"], "wrong SGLang prefix")
    if arm == "candidate":
        start, end = window["initial"], window["final"]
        require(end["hits"] - start["hits"] == 64 * reference["cached"], "wrong Rattle prefix")
        require(end["terminals"] - start["terminals"] == 64, "terminal imbalance")
        for key in ("cancelled", "stale"):
            require(start[key] == end[key], f"unexpected {key}")
        for sample in (start, end):
            require(all(sample[k] == 0 for k in ("waiting", "active", "pinned", "committed", "inflight")),
                    "host did not drain")


def launch_median(values):
    if any(x is None or not math.isfinite(x) or x <= 0 for x in values):
        return None
    return median(values)


def summarize(report, workload):
    launches = report["launches"]
    require(report.get("complete") and [s["arm"] for s in launches] == ARMS, "incomplete ABBA run")
    require(list(workload) == [f"ab-{i:02}" for i in range(12)], "incomplete reference")
    calibration = controls(report["calibration"])
    valid = dict(calibration["valid"])
    medians = {key: [] for key in valid}
    floor = launches[0]["floor_mib"]
    for launch in launches:
        arm = launch["arm"]
        require(list(launch["windows"]) == list(workload), "changed window order")
        require(all(abs(launch[key] - floor) <= 16 for key in ("floor_mib", "after_mib")),
                "device did not return to baseline")
        samples = []
        members = set()
        for pair, window in launch["windows"].items():
            check_window(window, workload[pair], arm)
            before, after = window["before"], window["after"]
            roots = {"sglang"} if arm == "base" else {"host", "frontend", "model"}
            require(set(before["roots"]) == roots, "wrong engine roots")
            usage = delta(before, after, 64)
            require(usage == window["usage"], "counter mismatch")
            members.add(tuple((p["pid"], p["start_ticks"], p["ppid"]) for p in before["processes"]))
            if not usage["valid"]["tree"] or usage["process_count"] < 3 or len(members) != 1:
                for key in (CPU, *MEMORY):
                    valid[key] = False
            cpu = usage[CPU]
            elapsed = window["elapsed"]
            seconds = (after["monotonic_ns"] - before["monotonic_ns"]) / 1e9
            if (before.get("boundary") != "open" or after.get("boundary") != "close"
                    or not 0 < elapsed <= seconds or seconds - elapsed > .050 or cpu is None or cpu <= 0
                    or cpu * 64 > 1000 * seconds * len(report["affinity"])):
                valid[CPU] = False
            usage[GPU] = window[GPU] - launch["floor_mib"]
            samples.append(usage)
        for key in medians:
            values = [s[key] for s in samples]
            medians[key].append(launch_median(values))
    return dict(calibration=calibration, comparisons={
        key: comparison(values, valid[key]) for key, values in medians.items()
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    parser.add_argument("tickets", type=Path)
    args = parser.parse_args()
    a, b = args.resources, args.tickets
    for folder, mode in ((a, "resources"), (b, "native-tickets")):
        receipt = json.loads((folder / "receipt.json").read_text())
        require(receipt["mode"] == mode and receipt["exit_code"] == 0, "invalid run receipt")
    require(json.loads((b / "confirm/summary.json").read_text())["correct"], "invalid reference")
    x, y = (json.loads((folder / "inputs.json").read_text()) for folder in (a, b))
    for name in ("sgl", "front", "serving/compute_worker.py", "serving/qwen.py", "bench/native.py"):
        require(x[name] == y[name], f"changed {name}")
    records = [json.loads(s) for s in (b / "confirm/workload.jsonl").read_text().splitlines()]
    result = summarize(json.loads((a / "resources.json").read_text()),
                       {r["pair"]: r for r in records if r["pair"].startswith("ab-")})
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
