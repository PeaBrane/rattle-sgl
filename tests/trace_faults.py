"""Check fault detection on a completed device_parity --mode pd --replay-pd --model mock report.

Run with python -B -m tests.trace_faults REPORT. Each replay uses fresh
loopback checksum pools. The input report is read only.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from serving.compute_worker import CONFIG, REPLY
from serving.pd_device import LANES
from tests import pd_replay
from tests.test_compute_worker import _batch, _row


PREFILL, DECODE, PD, DP = range(len(LANES))


def reply_rows(report, index):
    return list(REPLY.iter_unpack(bytes.fromhex(report["batches"][index][2])))


def with_reply(report, index, replies):
    batches = report["batches"].copy()
    lane, frame, _ = batches[index]
    batches[index] = lane, frame, b"".join(REPLY.pack(*row) for row in replies).hex()
    return {**report, "batches": batches}


def expect_mismatch(report, index, row):
    lane = LANES[report["batches"][index][0]]
    try:
        pd_replay.replay("mock", report)
    except pd_replay.ReplayMismatch as exc:
        assert (exc.index, exc.lane, exc.row) == (index, lane, row), str(exc)
        return exc
    raise AssertionError(f"replay accepted corrupted batch {index} on {lane}, row {row}")


def altered_token(report):
    # Prefer a nonfirst row when the recorded schedule contains a batch.
    index = max((i for i, (lane, _, _) in enumerate(report["batches"]) if lane in (PREFILL, DECODE)),
                key=lambda i: len(report["batches"][i][2]))
    replies = reply_rows(report, index)
    row = len(replies) - 1
    original = replies[row]
    rid, ticket, token, eos = original
    changed = rid, ticket, 97 + (token - 97 + 1) % 26, eos
    replies[row] = changed
    mismatch = expect_mismatch(with_reply(report, index, replies), index, row)
    assert (mismatch.expected, mismatch.actual) == (changed, original)
    return {"batch": index, "lane": mismatch.lane, "row": row}


def stale_ticket(report):
    first, second, *_ = (i for i, (lane, _, _) in enumerate(report["batches"]) if lane == PD)
    (older,) = reply_rows(report, first)
    (original,) = reply_rows(report, second)
    rid, ticket, token, eos = original
    assert older[0] == rid and older[1] != ticket, "expected two PD chunks for the cold request"
    changed = rid, older[1], token, eos
    mismatch = expect_mismatch(with_reply(report, second, [changed]), second, 0)
    assert (mismatch.expected, mismatch.actual) == (changed, original)
    return {"batch": second, "lane": mismatch.lane, "row": 0}


def missing_reply(report):
    # At the end of the tape no subsequent read can expose an unread receipt.
    index = len(report["batches"]) - 1
    lane = LANES[report["batches"][index][0]]
    truncated = with_reply(report, index, reply_rows(report, index)[:-1])
    try:
        pd_replay.replay("mock", truncated)
    except pd_replay.ReplayFormatError as exc:
        assert (exc.index, exc.lane) == (index, lane), str(exc)
        return {"batch": index, "lane": lane}
    raise AssertionError(f"replay accepted a missing reply in final batch {index} on {lane}")


def physical_slot(row, position, width):
    page, offset = divmod(position, width)
    return row.pages[page], offset


def stale_copy(report, rows_by_batch, transfer_lane, forward_lane, case):
    _, _, width, _ = CONFIG.unpack(bytes.fromhex(report["configs"][PREFILL]))
    rid = next(row["rid"] for row in report["arms"]["native"]["requests"] if row["case"] == case)
    batches = report["batches"]
    index, row, forward = next(
        (index, row, plan)
        for index, (lane, _, _) in enumerate(batches)
        if lane == forward_lane
        for row, plan in enumerate(rows_by_batch[index])
        if plan.rid == rid
    )
    assert forward.start > 0, f"{case} must read a cached predecessor"
    slot = physical_slot(forward, forward.start - 1, width)
    changed = batches.copy()
    cuts = []
    for copy_index, (lane, _, receipt) in enumerate(batches[:index]):
        if lane != transfer_lane:
            continue
        plans = rows_by_batch[copy_index]
        # Both cold and warm can return the same slot before append consumes it.
        shortened = [
            replace(plan, tokens=plan.tokens[:-1])
            if len(plan.tokens) > 1 and physical_slot(plan, plan.start + len(plan.tokens) - 1, width) == slot
            else plan
            for plan in plans
        ]
        if shortened == plans:
            continue
        frame = _batch(*(_row(plan.rid, plan.ticket, plan.start, plan.pages, plan.tokens)
                         for plan in shortened))
        changed[copy_index] = lane, frame.hex(), receipt
        cuts.append(copy_index)
    assert cuts, (case, "no transfer supplies the cached predecessor")
    mismatch = expect_mismatch({**report, "batches": changed}, index, row)
    assert mismatch.expected == reply_rows(report, index)[row]
    assert mismatch.actual[:2] == mismatch.expected[:2] and mismatch.actual[3] == mismatch.expected[3]
    assert mismatch.actual[2] != mismatch.expected[2]
    return {"copies": cuts, "batch": index, "lane": mismatch.lane, "row": row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions are required")
    report = json.loads(args.report.read_text())
    if (report.get("mode"), report.get("model"), report.get("replay_pd"),
            report.get("stage"), report.get("exit_code")) != ("pd", "mock", True, "complete", 0):
        parser.error("expected a completed mock PD replay report")
    pd_replay.replay("mock", report)
    rows_by_batch = [rows for _, _, rows, _ in pd_replay.decoded(report)]
    results = {
        "altered_token": altered_token(report),
        "stale_ticket": stale_ticket(report),
        "missing_reply": missing_reply(report),
        "stale_pd": stale_copy(report, rows_by_batch, PD, DECODE, "cold"),
        "stale_dp": stale_copy(report, rows_by_batch, DP, PREFILL, "append"),
    }
    pd_replay.replay("mock", report)
    print(json.dumps({"clean_replays": 2, "clean_batches": len(report["batches"]), "faults": results}))


if __name__ == "__main__":
    main()
