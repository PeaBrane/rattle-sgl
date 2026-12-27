"""Teacher-force wave2.0 from a private split-worker tape on one GPU, without DMA.

python -B -m tests.batch_sensitivity --tape pd.json --model /path/to/Qwen3-0.6B --output out.json
Use --model mock for a CPU check of packing, lineage and teacher forcing only.
"""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

from serving.compute_worker import CONFIG, COUNT, REPLY, _read_batch
from serving.driver import Mock, Row
from serving.pd_device import MAGIC, _qwen


TARGET = 17
WAVE = (17, 18, 19)
PAIR = (25, 57960)
# A is checked against the captured tape. B is a hypothesis from reverse-copy
# tickets 249/272/278. Neither original Python arm recorded its decode batches.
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


def difference(left, right):
    delta = left.float() - right.float()
    return dict(unequal=delta.count_nonzero().item(), max_abs=delta.abs().max().item())


def run_plan(worker, planes, width, plan, history, smoke=False):
    steps, outputs, snapshots = [], [], []
    if planes:
        import torch

        with torch.cuda.stream(worker.stream):
            for plane in planes:
                plane.zero_()
    for rows in plan:
        tokens = worker.forward(rows)
        outputs.append(tokens)
        row = rows[0]
        if row.rid != TARGET:
            continue
        end = row.start + len(row.tokens)
        assert end == 51 + len(steps)
        step = dict(end=end, batch=[[r.rid, r.start] for r in rows], greedy=tokens[0],
                    tape_token=history[end])
        steps.append(step)
        if planes:
            # Clone before replay reuses the graph's output. Inspect the whole
            # starting prefix once, then only the newly written slot per step.
            logits = worker.last_logits[0].float().cpu()
            step.update(scores(logits))
            assert step["greedy"] == tokens[0]
            if end == 51:
                kv = torch.stack([p[row.pages].flatten(0, 1)[:end] for p in planes])
            else:
                page, offset = divmod(end - 1, width)
                kv = torch.stack([p[row.pages[page], offset] for p in planes])
            snapshots.append((logits, kv.cpu()))
        if smoke and len(steps) == 4:
            break
    assert len(steps) == (4 if smoke else 11)
    return dict(steps=steps, all_predictions=outputs), snapshots


def compare(left, right):
    a, av = left
    b, bv = right
    changes = []
    for i, (one, two) in enumerate(zip(av, bv, strict=True)):
        changes.append(dict(end=a["steps"][i]["end"], logits=difference(one[0], two[0]),
                            kv=difference(one[1], two[1])))
    same_shape = [s["batch"] for s in a["steps"]] == [s["batch"] for s in b["steps"]]
    same = a["all_predictions"] == b["all_predictions"] if same_shape else None
    target = [s["greedy"] for s in a["steps"]] == [s["greedy"] for s in b["steps"]]
    return dict(all_predictions_equal=same, target_predictions_equal=target, target_changes=changes,
                target_exact=target and all(not d[k]["unequal"] for d in changes for k in ("kv", "logits")))


def reference(model, history, runs):
    if model == "mock":
        values = [Mock(4, 16).forward([Row(TARGET, 1, 0, list(range(4)), history[:end])])[0]
                  for end in range(51, 62)]
        assert all([s["greedy"] for s in report["steps"]] == values for report, _ in runs.values())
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
        for report, snapshots in runs.values():
            observed = snapshots[i][0]
            delta = observed - logits
            step = report["steps"][i]
            step["reference_gap"] = (logits.max() - logits[step["greedy"]]).item()
            step["centered_relative_l2"] = (
                (delta - delta.mean()).norm() / (logits - logits.mean()).norm()
            ).item()
    torch.cuda.synchronize()
    return dict(kind="HF eager BF16, full prefix, use_cache=False", steps=steps)


def run(args, report, save):
    data = args.tape.read_bytes()
    report["tape_sha256"] = hashlib.sha256(data).hexdigest()
    layout, plans, history = extract(json.loads(data))
    pages, width, _ = layout
    report.update(stage="load", schedules=SCHEDULES, layout=layout, pair=PAIR,
                  target=TARGET, tape_first_eleven=history[51:62])
    save()
    if args.model == "mock":
        worker, planes = None, ()
    else:
        import torch

        worker, planes = _qwen(args.model, *layout)
        report["gpu"] = str(torch.cuda.get_device_properties(worker.stream.device))
        report["torch"] = torch.__version__
    runs = {}
    for key in ("smoke_A", "smoke_B", "A1", "B1", "B2", "A2"):
        smoke = key.startswith("smoke")
        name = key[-1] if smoke else key[0]
        report["stage"] = key
        result = run_plan(worker or Mock(pages, width), planes, width, plans[name], history, smoke)
        report["runs"][key] = result[0]
        if not smoke:
            runs[key] = result
        save()
    comparisons = report["comparisons"] = {}
    for a, b in (("A1", "A2"), ("B1", "B2"), ("A1", "B1")):
        comparisons[a + "_" + b] = compare(runs[a], runs[b])
    last = {key: result[0]["steps"][-1]["greedy"] for key, result in runs.items()}
    report["output_11"] = last
    report["repeated_exact"] = all(comparisons[key]["target_exact"]
                                   and comparisons[key]["all_predictions_equal"]
                                   for key in ("A1_A2", "B1_B2"))
    report["common_prefix_greedy"] = all(
        step["greedy"] == step["tape_token"]
        for result, _ in runs.values() for step in result["steps"][:-1]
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions are required")
    if args.output.resolve() == args.tape.resolve():
        parser.error("output would overwrite tape")
    report = dict(stage="input", model=args.model, runs={},
                  scope="single worker, no DMA, teacher-forced A captured and B inferred")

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
