"""Teacher-force wave2.0 from a private split-worker tape on one native compute worker.

python -B -m tests.batch_sensitivity --tape pd.json --model /path/to/Qwen3-0.6B --output out.json
Use --model mock for a CPU check of packing, lineage and teacher forcing only.
"""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

from tests import reactor
from tests.executor import executor_path
from tests.wire import CONFIG, COUNT, REPLY, _read_batch
from tests.lane_proxy import PD_MAGIC as MAGIC
from tests.gpu_correctness import native_forward


TARGET = 17
WAVE = (17, 18, 19)
PAIR = (25, 57960)
# A is checked against the captured tape. B is a hypothesis from reverse-copy
# tickets 249/272/278. Only the first schedule was captured.
SCHEDULES = {"A": (1, 1, 1, 3, 2, 3, 3, 3, 3, 3), "B": (1, 1, 3, 2, 2, 3, 3, 3, 3, 3)}


def extract(tape):
    """Retain the actual cache builders, their chunk shapes and the wave's worker rows."""
    assert tape["mode"] == "pd" and tape["replay_pd"]
    configs = [CONFIG.unpack(bytes.fromhex(c)) for c in tape["configs"]]
    assert configs == [(MAGIC + i, 256, 16, 8) for i in range(4)]
    _, pages, width, limit = configs[0]
    records = {r["rid"]: r for r in tape["arms"]["native"]["requests"]}
    assert records[TARGET]["case"] == "wave2.0" and len(records[TARGET]["prompt"]) == 51
    histories = {rid: r["prompt"] + r["tokens"] for rid, r in records.items()}
    builders, captured = [], []
    decode = {rid: [] for rid in WAVE}
    for lane, frame, reply in tape["batches"]:
        if lane >= 2:
            continue
        stream = BytesIO(bytes.fromhex(frame))
        count, = COUNT.unpack(stream.read(COUNT.size))
        assert 0 < count <= limit
        rows = _read_batch(stream, count, pages, width)
        assert not stream.read(1)
        for row, result in zip(rows, REPLY.iter_unpack(bytes.fromhex(reply)), strict=True):
            end = row.start + len(row.tokens)
            assert result[:2] == (row.rid, row.ticket)
            assert row.tokens == histories[row.rid][row.start:end]
            if row.rid in WAVE:
                assert result[2:] == (histories[row.rid][end], 0)
        if lane == 0 and any(r.rid in (*WAVE, 5, 6, 7) for r in rows):
            builders.append(rows)
        if lane == 1 and any(r.rid == TARGET for r in rows):
            captured.append(tuple(r.rid for r in rows))
            for row in rows:
                assert len(row.tokens) == 1
                decode[row.rid].append(row)
    assert captured[:10] == [WAVE[:size] for size in SCHEDULES["A"]]
    assert [[(r.rid, r.start, len(r.tokens)) for r in batch] for batch in builders] == [
        [(5, 0, 49)], [(6, 0, 128), (7, 0, 128)], [(6, 128, 5), (7, 128, 45)],
        [(17, 48, 3)], [(18, 128, 7), (19, 160, 15)],
    ]
    plans = {}
    for name, sizes in SCHEDULES.items():
        cursors = {rid: iter(rows) for rid, rows in decode.items()}
        steps = [[next(cursors[rid]) for rid in WAVE[:size]] for size in sizes]
        # Keep the companions' prefill between the first two decodes as on tape.
        plan = builders[:4] + steps[:1] + builders[4:] + steps[1:]
        validate(plan, histories, width)
        plans[name] = plan
    return (pages, width, limit), plans, histories[TARGET]


def validate(plan, histories, width):
    """Every slot read must have the exact causal history, including shared pages."""
    slots = {}
    for rows in plan:
        pages = [p for row in rows for p in row.pages]
        assert len(pages) == len(set(pages))
        for row in rows:
            end = row.start + len(row.tokens)
            history = histories[row.rid]
            for pos in range(end):
                slot = row.pages[pos // width] * width + pos % width
                if pos < row.start:
                    assert slots[slot] == history[:pos + 1], (row.rid, pos, slot)
                else:
                    slots[slot] = history[:pos + 1]


def scores(logits):
    values, ids = logits.topk(2)
    a, b = logits[list(PAIR)].tolist()
    return dict(greedy=logits.argmax().item(), top2_ids=ids.tolist(), top2_logits=values.tolist(),
                top2_gap=(values[0] - values[1]).item(), pair_logits=[a, b], pair_margin=a - b)


def run_plan(forward, plan, history, smoke=False):
    steps, outputs = [], []
    for rows in plan:
        tokens = forward(rows)
        outputs.append(tokens)
        row = rows[0]
        if row.rid != TARGET:
            continue
        end = row.start + len(row.tokens)
        assert end == 51 + len(steps)
        step = dict(end=end, batch=[[r.rid, r.start] for r in rows], greedy=tokens[0],
                    tape_token=history[end])
        steps.append(step)
        if smoke and len(steps) == 4:
            break
    assert len(steps) == (4 if smoke else 11)
    return dict(steps=steps, all_predictions=outputs)


def compare(left, right):
    pairs = list(zip(left["steps"], right["steps"], strict=True))
    same_shape = all(a["batch"] == b["batch"] for a, b in pairs)
    same = left["all_predictions"] == right["all_predictions"] if same_shape else None
    changes = [dict(end=a["end"], left=a["greedy"], right=b["greedy"])
               for a, b in pairs if a["greedy"] != b["greedy"]]
    return dict(all_predictions_equal=same, target_predictions_equal=not changes, target_changes=changes)


def reference(model, history, runs):
    if model == "mock":
        values = [reactor.expected_tokens(history[:end], 1)[0] for end in range(51, 62)]
        assert all([s["greedy"] for s in report["steps"]] == values for report in runs.values())
        return dict(kind="mock checksum", greedy=values)

    import torch
    from transformers import AutoModelForCausalLM

    ref = AutoModelForCausalLM.from_pretrained(
        model, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="eager",
    ).cuda().eval()
    steps = []
    for i, end in enumerate(range(51, 62)):
        ids = torch.tensor([history[:end]], device="cuda")
        logits = ref(ids, use_cache=False, logits_to_keep=1).logits[0, 0].float().cpu()
        steps.append(dict(end=end, **scores(logits)))
        for report in runs.values():
            step = report["steps"][i]
            step["reference_gap"] = (logits.max() - logits[step["greedy"]]).item()
    torch.cuda.synchronize()
    return dict(kind="HF eager BF16, full prefix, use_cache=False", steps=steps)


def run(args, report, save):
    data = args.tape.read_bytes()
    report["tape_sha256"] = hashlib.sha256(data).hexdigest()
    layout, plans, history = extract(json.loads(data))
    report.update(stage="load", schedules=SCHEDULES, layout=layout, pair=PAIR,
                  target=TARGET, tape_first_eleven=history[51:62])
    save()
    report["worker"] = str(executor_path(args.worker))
    runs = {}
    # validate() checks every consumed prefix was built within this plan.
    # Running in one pool also exercises reuse after a different schedule.
    with native_forward(args.model, layout, args.worker) as forward:
        for key in ("smoke_A", "smoke_B", "A1", "B1", "B2", "A2"):
            smoke = key.startswith("smoke")
            name = key[-1] if smoke else key[0]
            report["stage"] = key
            result = run_plan(forward, plans[name], history, smoke)
            report["runs"][key] = result
            if not smoke:
                runs[key] = result
            save()
    comparisons = report["comparisons"] = {}
    for a, b in (("A1", "A2"), ("B1", "B2"), ("A1", "B1")):
        comparisons[a + "_" + b] = compare(runs[a], runs[b])
    last = {key: result["steps"][-1]["greedy"] for key, result in runs.items()}
    report["output_11"] = last
    report["repeated_exact"] = all(comparisons[key]["target_predictions_equal"]
                                   and comparisons[key]["all_predictions_equal"]
                                   for key in ("A1_A2", "B1_B2"))
    report["common_prefix_greedy"] = all(
        step["greedy"] == step["tape_token"]
        for result in runs.values() for step in result["steps"][:-1]
    )
    report["reproduced_pair"] = (report["repeated_exact"] and report["common_prefix_greedy"]
                                 and (last["A1"], last["B1"]) == PAIR)
    report["stage"] = "reference"
    save()
    report["reference"] = reference(args.model, history, runs)
    if not report["repeated_exact"]:
        raise AssertionError("within-schedule repeat mismatch")
    report["stage"] = "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tape", type=Path, required=True)
    parser.add_argument("--model", required=True, help="local Qwen3-0.6B directory or mock")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions are required")
    if args.output.resolve() == args.tape.resolve():
        parser.error("output would overwrite tape")
    report = dict(stage="input", model=args.model, runs={},
                  scope="native greedy IDs, no DMA, teacher-forced A captured and B inferred")

    def save():
        args.output.write_text(json.dumps(report, allow_nan=False) + "\n")

    try:
        if args.model == "mock":
            run(args, report, save)
        else:
            import torch

            with torch.inference_mode():
                run(args, report, save)
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        save()
        print(json.dumps({k: report[k] for k in ("stage", "output_11", "repeated_exact",
                                                 "reproduced_pair", "error") if k in report}))


if __name__ == "__main__":
    main()
