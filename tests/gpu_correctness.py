"""Run on CUDA with python -m tests.gpu_correctness /path/to/Qwen3-0.6B."""

import json
import sys
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from serving.qwen import Qwen


@dataclass
class Row:
    rid: int
    start: int
    tokens: list[int]
    pages: list[int]
    ticket: int


@torch.inference_mode()
def check(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    reference = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).cuda().eval()
    engine = Qwen(model_dir, num_pages=12, page_size=16)
    pages = {1: [7, 1, 5], 2: [3, 6], 3: [7, 8, 4], 4: [6, 3]}
    history = {rid: [] for rid in pages}
    predictions = {}
    reports = []

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def batch(*updates):
        rows = [
            Row(rid, len(history[rid]), tokens, pages[rid], len(reports) + i)
            for i, (rid, tokens) in enumerate(updates)
        ]
        actual = engine.forward(rows)
        logits = engine.last_logits.float()
        if actual != logits.argmax(-1).tolist() or len(actual) != len(rows):
            raise AssertionError(f"invalid greedy result {actual}")
        for row, token, observed in zip(rows, actual, logits, strict=True):
            rid = row.rid
            history[rid].extend(row.tokens)
            predictions[rid] = [token]
            # Recompute the exact logical sequence from scratch, independently
            # of physical placement and the engine's incremental attention.
            ids = torch.tensor([history[rid]], device="cuda")
            expected = reference(ids, use_cache=False, logits_to_keep=1).logits[0, 0].float()
            delta = observed - expected
            error = (delta - delta.mean()).norm() / (expected - expected.mean()).norm()
            reports.append({
                "ticket": row.ticket,
                "rid": rid,
                "length": len(history[rid]),
                "greedy": token,
                "hf_greedy": expected.argmax().item(),
                "hf_gap": (expected.max() - expected[token]).item(),
                "centered_relative_l2": error.item(),
                "max_abs": delta.abs().max().item(),
            })

    numbers = encode(", ".join(map(str, range(1, 21))))
    days = encode(" Monday Tuesday Wednesday Thursday Friday Saturday Sunday" * 4)
    batch((1, numbers[:13]), (2, days[:17]))
    batch((2, predictions[2]), (1, numbers[13:31]))

    # Fork a completed page. Both continuations must keep that page read-only.
    history[3] = history[1][:16]
    colors = encode(" red green blue" * 6)
    batch((3, colors[:14]), (1, predictions[1]), (2, predictions[2]))
    for order in ((1, 2, 3), (3, 1, 2), (2, 3, 1), (1, 3, 2)):
        batch(*[(rid, predictions[rid]) for rid in order])

    # Retire 2 and immediately reuse its dirty pages in reverse order.
    capitals = encode("The capital of Italy is Rome. The capital of Japan is Tokyo. "
                      "The capital of France is")
    batch((1, predictions[1]), (4, capitals), (3, predictions[3]))
    batch((4, predictions[4]), (3, predictions[3]), (1, predictions[1]))

    # Reuse the whole pool and cross another page during single-row replay.
    pages[5] = [9, 1, 7, 2, 6, 5, 3, 8, 4, 0, 11, 10]
    history[5] = []
    long_prompt = encode("The quick brown fox jumps over the lazy dog. " * 20)
    batch((5, long_prompt[:143]))
    for _ in range(4):
        batch((5, predictions[5]))

    # BF16 kernels can round close candidates differently. Check the entire
    # logit vector as well as requiring exact matches on decisive predictions.
    mismatches = [r for r in reports if r["greedy"] != r["hf_greedy"]]
    failures = [r for r in reports if not (
        r["centered_relative_l2"] <= 0.15 and r["hf_gap"] <= 0.5
    )]
    summary = {
        "rows": len(reports),
        "exact": len(reports) - len(mismatches),
        "max_centered_relative_l2": max(r["centered_relative_l2"] for r in reports),
        "max_abs": max(r["max_abs"] for r in reports),
        "max_hf_gap": max(r["hf_gap"] for r in reports),
        "mismatches": mismatches,
        "failures": failures,
    }
    print(json.dumps(summary), flush=True)
    if failures or len(mismatches) * 10 > len(reports):
        raise AssertionError("paged logits or greedy agreement outside BF16 tolerances")


if __name__ == "__main__":
    check(sys.argv[1])
