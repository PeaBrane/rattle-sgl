"""Check both saved CUDA traces without a GPU or a model installation."""
import json
from pathlib import Path
import sys


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check(directory):
    reports = [json.loads((directory / f"hybrid-{rank}.json").read_text()) for rank in range(2)]
    for rank, report in enumerate(reports):
        require(report["passed"] and report["rank"] == rank, "incomplete rank")
        require(report["seed"] == 20261226 and report["slice"] == "M*EME", "unexpected fixture")
        require(len(report["plans"]) == 7, "incomplete plan history")
    for version, (leader, follower) in enumerate(zip(*(r["plans"] for r in reports), strict=True), 1):
        require(leader["version"] == version, "plan sequence")
        for field in ("version", "tickets", "rids", "start", "length", "pages"):
            require(leader[field] == follower[field], f"divergent {field}")
        require(leader["errors"]["logits"] == follower["errors"]["logits"], "divergent logits")
        batch = len(leader["rids"])
        row_bytes = batch * leader["length"] * 2688 * 2
        expected = [["sum", layer, row_bytes] for layer in range(5)]
        expected.append(["gather", "head", batch * 65536 * 2])
        for plan in (leader, follower):
            require(plan["collective_input_bytes"] == expected, "wrong collective order or size")
            trace = plan["launches"]
            for family, minimum in (("convolution", 2), ("recurrent", 2), ("experts", 4),
                                    ("paged_attention", 1)):
                require(sum(event["calls"] for event in trace[family]) >= minimum,
                        f"missing {family} launches in plan {version}")
            for op, minimum in (("allreduce", 5), ("allgather", 1)):
                count = sum(e["calls"] for e in trace["tp"] if op in e["name"].lower())
                require(count >= minimum, f"missing {op} in plan {version}")
    stats = reports[0]["scheduler"]
    require(stats["hits"] == 256 and all(stats[k] == 0 for k in
            ("active", "waiting", "pinned", "committed")), "unexpected final accounting")
    print("Verified both ranks and seven plans, including repeated kernel and collective counts.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
