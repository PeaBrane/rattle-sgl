"""Check native SGL2 greedy replies against fresh full-prefix predictions."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import socket

from tests import reactor
from tests.executor import executor_command
from tests.wire import CONFIG, EOS, MAGIC, REPLY, _read_exact
from tests.fixtures.driver import Row
from tests.reactor_worker import child
from tests.wire import _batch, _row


@contextmanager
def native_forward(model, layout, worker=None):
    """Drive explicit physical pages through one native compute worker."""
    with child(*executor_command(model, worker=worker)) as process:
        port = reactor.listen_port(process.stdout, b"DEVICE")
        with socket.create_connection((reactor.HOST, port), timeout=500) as link, link.makefile("rb") as replies:
            link.sendall(CONFIG.pack(MAGIC, *layout))
            assert _read_exact(replies, 4) == b"RDY2"

            def forward(rows):
                link.sendall(_batch(*(_row(r.rid, r.ticket, r.start, r.pages, r.tokens) for r in rows)))
                tokens = []
                for row in rows:
                    rid, ticket, token, eos = REPLY.unpack(_read_exact(replies, REPLY.size))
                    assert (rid, ticket) == (row.rid, row.ticket), (row, rid, ticket)
                    assert 0 <= token < 151936 and eos == (token in EOS), (token, eos)
                    tokens.append(token)
                return tokens

            yield forward


def reference(model):
    if model == "mock":
        def checksum(history, token):
            expected, = reactor.expected_tokens(history, 1)
            assert expected == token, (history, token, expected)
            return {"checksum": expected}

        return lambda text: list(text.encode()), checksum

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    hf = AutoModelForCausalLM.from_pretrained(
        model, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="eager",
    ).cuda().eval()

    @torch.inference_mode()
    def oracle(history, token):
        ids = torch.tensor([history], device="cuda")
        logits = hf(ids, use_cache=False, logits_to_keep=1).logits[0, 0].float()
        return {"hf_greedy": logits.argmax().item(), "hf_gap": (logits.max() - logits[token]).item()}

    return lambda text: tokenizer.encode(text, add_special_tokens=False), oracle


def exercise(forward, encode, oracle):
    pages = {1: [7, 1, 5], 2: [3, 6], 3: [7, 8, 4], 4: [6, 3]}
    history = {rid: [] for rid in pages}
    predictions = {}
    reports = []

    def batch(*updates):
        rows = [
            Row(rid, len(reports) + i, len(history[rid]), pages[rid], tokens)
            for i, (rid, tokens) in enumerate(updates, 1)
        ]
        for row, token in zip(rows, forward(rows), strict=True):
            rid = row.rid
            history[rid].extend(row.tokens)
            predictions[rid] = [token]
            reports.append({
                "ticket": row.ticket,
                "rid": rid,
                "length": len(history[rid]),
                "greedy": token,
                **oracle(history[rid], token),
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
    batch((1, predictions[1]), (4, capitals[:31]), (3, predictions[3]))
    batch((4, predictions[4]), (3, predictions[3]), (1, predictions[1]))

    # Reuse the whole pool and cross another page during single-row replay.
    pages[5] = [9, 1, 7, 2, 6, 5, 3, 8, 4, 0, 11, 10]
    history[5] = []
    long_prompt = encode("The quick brown fox jumps over the lazy dog. " * 20)
    batch((5, long_prompt[:143]))
    for _ in range(4):
        batch((5, predictions[5]))
    return reports


def check(model_dir, worker=None):
    encode, oracle = reference(model_dir)
    with native_forward(model_dir, (12, 16, 8), worker) as forward:
        reports = exercise(forward, encode, oracle)
    if model_dir == "mock":
        print(json.dumps({"rows": len(reports), "exact": len(reports), "reference": "checksum"}))
        return

    # SGL2 exposes token IDs. Bound BF16 disagreements by the loss against
    # the best independent full-prefix logit as well as the mismatch count.
    mismatches = [r for r in reports if r["greedy"] != r["hf_greedy"]]
    failures = [r for r in reports if not r["hf_gap"] <= 0.5]
    summary = {
        "rows": len(reports),
        "exact": len(reports) - len(mismatches),
        "max_hf_gap": max(r["hf_gap"] for r in reports),
        "mismatches": mismatches,
        "failures": failures,
    }
    print(json.dumps(summary, allow_nan=False), flush=True)
    if failures or len(mismatches) * 10 > len(reports):
        raise AssertionError("native greedy agreement outside BF16 tolerances")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="local Qwen3-0.6B directory or mock")
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions required")
    check(args.model, args.worker)
