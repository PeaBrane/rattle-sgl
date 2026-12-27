"""Validate paired EP2 traces without torch or access to either GPU."""

import hashlib
import json
import sys
from pathlib import Path


# name, ordered request IDs, start, new tokens per request, cancellation point
CASES = (
    ("cancel-dispatch", (1, 2), 0, 1, 0),
    ("cancel-between", (1, 2), 0, 1, "between"),
    ("cancel-combine", (1, 2), 0, 1, 1),
    ("asymmetric", (1, 2), 0, 1, None),
    ("idle", (1,), 0, 1, None),
    ("prefill", (1,), 0, 128, None),
    ("tail", (1,), 128, 19, None),
    ("decode", (1,), 147, 1, None),
    ("fork", (2, 3), 128, 19, None),
    ("fork-decode", (2, 3), 147, 1, None),
)


def need(condition, reason):
    if not condition:
        raise AssertionError(reason)


def traffic(matrix, rank, stage):
    a, b, c, d = matrix
    send, receive = ((a, b), (a, c)) if rank == 0 else ((c, d), (b, d))
    return list(send + receive if stage == 0 else receive + send)


def check_gate(record, stop, matrix, count):
    plan = record["plan"]
    identity = [plan[k] for k in ("epoch", "seq", "tag", "count")]
    expected = [(0, 0), (1, 0), (1, 1)]
    for i in range(count):
        expected += [(2, 0), (2, 1)]
        if stop == i:
            expected.append((4, 0))
        expected += [(3, 0), (3, 1)]
        if stop == "between":
            expected.append((4, 0))
    expected += [(5, 0), (6, 0), (6, 1)]
    accepted, rejects = [], set()
    prior = None
    for command, response in record["history"]:
        op, rank = command[:2]
        need(len(command) == 12 and len(response) == 14, "bad wire length")
        if not response[0]:
            need(prior == response[1:], "refusal mutated EP cursor")
            rejects.add((op, command[3] == plan["seq"], command[-1]))
            continue
        need(command[2:6] == identity == response[1:5], "stale command accepted")
        need(response[-4:] == matrix, "matrix changed")
        if op in (0, 1):
            need(command[7:11] == matrix, "wrong agreed matrix")
        if op in (2, 3):
            i = command[6]
            need(i == prior[4] and i < count, "ordinal mismatch")
            need(command[7:11] == traffic(matrix, rank, i), "wire split mismatch")
            need(command[-1] == int(op == 3), "missing quiescence")
        if op == 5:
            need(response[5] == count and response[9] == (1 if stop is None else 2),
                 "wrong decision boundary")
        accepted.append((op, rank))
        prior = response[1:]
    need(accepted == expected and prior[5:7] == [4, 4], "incomplete EP protocol")
    need({(2, True, 0), (3, False, 1), (3, True, 0), (5, True, 0)} <= rejects,
         "missing split, stale, result-only or early/duplicate finish refusal")


def check(directory):
    reports = [json.loads((directory / f"ep-{i}.json").read_text()) for i in (0, 1)]
    for rank, report in enumerate(reports):
        need(report["rank"] == rank and report["passed"] and report["synthetic"], "incomplete run")
        need(report["sglang"] == "0.5.6.post2" and report["seed"] == 20261226, "fixture mismatch")
        need(len(report["plans"]) == len(CASES), "missing cases")
    seen = 0
    worst = 0
    for seq, (name, rids, start, size, stop) in enumerate(CASES, 1):
        first, second = [r["plans"][seq - 1] for r in reports]
        for key in ("plan", "descriptor", "history", "decision", "events", "pins", "scheduler"):
            need(first[key] == second[key], f"{name} disagrees on {key}")
        d = first["descriptor"]
        cfg = d["cfg"]
        need((cfg["width"], cfg["experts"], cfg["inner"], cfg["shared"], cfg["topk"]) ==
             (2688, 128, 1856, 3712, 6), "incorrect expert shape")
        content = json.dumps(d, separators=(",", ":"), sort_keys=True).encode()
        tag = int.from_bytes(hashlib.blake2b(content, digest_size=8).digest(), "big") or 1
        need(first["plan"] == dict(epoch=19, seq=seq, tag=tag, count=2), "wrong plan")
        need(d["name"] == name and [row["rid"] for row in d["rows"]] == list(rids), "wrong batch")
        for row in d["rows"]:
            need(row["ticket"] > seen and row["start"] == start and len(row["tokens"]) == size,
                 "incorrect scheduler ticket or chunk")
            seen = row["ticket"]
        need(first["pins"] > 0 and d["sources"] == [i for i in range(len(rids)) for _ in range(size)],
             "missing pins or wrong token sources")
        matrix = [0] * 4
        for source, ids, weights in zip(d["sources"], d["ids"], d["weights"], strict=True):
            need(len(set(ids)) == len(ids) == len(weights) == 6 and ids[0] == 2, "incorrect route")
            need(abs(sum(weights) - 2.5) < 1e-5 and min(weights) > 0, "incorrect weights")
            for expert in ids:
                need(0 <= expert < 128, "bad expert")
                matrix[2 * source + expert // 64] += 1
        need(matrix == d["matrix"], "route matrix mismatch")
        if name == "idle":
            need(matrix == [6, 0, 0, 0], "missing idle peer")
        if name == "asymmetric" or stop is not None:
            need(matrix == [1, 5, 2, 4], "missing asymmetric traffic")
        count = 1 if stop in (0, "between") else 2
        check_gate(first, stop, matrix, count)
        for rank, record in enumerate((first, second)):
            need(len(record["stages"]) == count and record["weight_error"] < 1e-5, "partial run")
            for i, stage in enumerate(record["stages"]):
                split = traffic(matrix, rank, i)
                need(stage["ordinal"] == i and stage["split"] == split, "wrong transport order")
                need(stage["enqueued"] and stage["synchronized"], "unsynchronized work")
                need(stage["send_bytes"] == 5376 * sum(split[:2]) and
                     stage["recv_bytes"] == 5376 * sum(split[2:]), "payload mismatch")
                kernels = [k["name"].lower() for k in stage["launches"]]
                if matrix[1] or matrix[2]:
                    need(any("nccl" in n for n in kernels), "missing peer NCCL evidence")
                fused = sum("fused_moe_kernel" in n for n in kernels)
                need(fused == (2 if i == 0 and sum(split[2:]) else 0), "missing or extra expert kernels")
            if count == 2 and rank < len(rids):
                for key in ("assignment", "output"):
                    rel = record["reference"][key]["max_rel_l2"]
                    need(0 <= rel <= 0.04, "numerical error")
                    worst = max(worst, rel)
        abort = stop is not None
        need(first["decision"] == ("abort" if abort else "commit"), "wrong disposition")
        terminal = abort or size == 1
        for rid, event in zip(rids, first["events"], strict=True):
            need(event["rid"] == rid and event["finished"] == terminal, "wrong event")
            need(event["reason"] == ("cancelled" if abort else "length" if terminal else ""),
                 "bad termination reason")
            need((event["token"] is None) == (abort or size == 128), "publication mismatch")
        if terminal:
            stats = first["scheduler"]
            need(not any(stats[k] for k in ("active", "waiting", "pinned", "committed")), "leaked pins")
            if abort:
                need(stats["cached"] == 0, "cancelled prefix published")
    need(first["scheduler"]["hits"] == 256, "missing scheduler prefix hits")
    print(f"EP2 verified {len(CASES)} paired receipts, 3 aborts, worst relative L2 {worst:.6g}")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
