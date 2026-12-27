"""CUDA regressions. Run python -m tests.speculative MODEL_DIR ./sgl ./spec."""

import json
import sys
from contextlib import closing
from dataclasses import replace

import torch
from transformers import AutoTokenizer

from serving.driver import Driver
from serving.qwen import Qwen
from serving.speculative import open_decoder


def greedy(model, scheduler, prompt, count):
    with closing(Driver(scheduler, 3, model.page_size, 1, 128)) as driver:
        assert driver.submit(1, prompt, count)
        output = []
        for _ in range(count):
            rows = driver.plan()
            event, = driver.complete(rows, model.forward(rows))
            output.append(event.token)
        assert event.reason == "length"
        return output


def snapshot(model, trial, start, end):
    width = model.page_size
    slots = [trial.pages[i // width] * width + i % width for i in range(start, end)]
    indices = torch.tensor(slots, device="cuda")
    return torch.stack([
        cache.flatten(0, 1).index_select(0, indices)
        for layer in model.layers for cache in layer.cache
    ], dim=1).cpu()


def drained(decoder):
    stats = decoder.driver.stats()
    assert not any(stats[name] for name in ("waiting", "active", "pinned", "committed")), stats
    assert stats["free"] + stats["cached"] == decoder.pool, stats
    return stats


def check_rollback(decoder, prompt, ref):
    model = decoder.model
    wrong = (ref[0] + 1) % len(model.embedding)
    decoder.start(prompt, 6)
    first = decoder.stage([wrong] * 4)
    assert first.pages[-1] == decoder.pool and len(first.target) == 5
    assert snapshot(model, first, 31, 35).count_nonzero().item()
    result = decoder.finish(first)
    assert result.accepted == 0 and result.keep == 31 and result.tokens == (ref[0],), result
    assert not snapshot(model, first, 31, 35).count_nonzero().item()
    assert decoder.driver.lookup(prompt + [wrong] * 4) == 16

    # An old completion and an altered copy of the current response must
    # neither publish output nor roll back the new forward's physical slots.
    trial = decoder.stage(ref[1:5])
    assert trial.base == 31 and trial.target == tuple(ref[1:6]), trial
    written = snapshot(model, trial, 31, 36)
    assert decoder.finish(first) is None
    assert not decoder.cancel(first.ticket)
    try:
        decoder.finish(replace(trial, target=(wrong,) * 5))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a forged completion")
    assert decoder.cancel(trial.ticket) and not decoder.cancel(trial.ticket)
    assert decoder.driver.stats()["pinned"] == 2
    assert torch.equal(snapshot(model, trial, 31, 36), written)
    result = decoder.finish(trial)
    assert result.reason == "cancelled" and result.keep == 31 and not result.tokens
    assert decoder.finish(trial) is None
    assert not snapshot(model, trial, 31, 36).count_nonzero().item()
    assert decoder.driver.lookup(prompt + ref) == 16
    assert drained(decoder)["cached"] == 1

    # Reuse the published prefix and a dirty physical page. Two matches
    # cross the boundary, then a forced mismatch invalidates the suffix.
    decoder.start(prompt, 8)
    wrong = (ref[2] + 1) % len(model.embedding)
    partial = decoder.stage([*ref[:2], wrong, wrong])
    assert partial.base == 16
    staged = snapshot(model, partial, 31, 35)
    result = decoder.finish(partial)
    assert result.accepted == 2 and result.keep == 33 and result.tokens == tuple(ref[:3]), result
    assert decoder.driver.lookup(prompt + ref) == 32
    assert not snapshot(model, partial, 32, 35).count_nonzero().item()
    full = decoder.stage(ref[3:7])
    assert full.base == 33 and full.pages[-1] != partial.pages[-1]
    assert torch.equal(staged[:2], snapshot(model, full, 31, 33))
    result = decoder.finish(full)
    assert result.accepted == 4 and result.reason == "length", result
    assert result.tokens == tuple(ref[3:8]) and decoder.history == prompt + ref[:8]
    assert decoder.finish(full) is None
    drained(decoder)


def check_late_cancel(decoder, prompt, ref):
    model = decoder.model
    assert decoder.driver.flush()
    decoder.start(prompt, 6)
    trial = decoder.stage(ref[:4])
    assert trial.base == 0 and trial.target == tuple(ref[:5])
    staged = snapshot(model, trial, 32, 35)
    assert staged.count_nonzero().item()
    # The pool is exactly three pages. Two belong to the prompt, leaving
    # only one possible destination when the accepted span crosses page two.
    destination, = set(range(decoder.pool)) - set(trial.pages)
    promoted = replace(trial, pages=(*trial.pages[:-1], destination))

    def stop_after_promotion():
        assert decoder.driver.stats()["pinned"] == 3
        assert decoder.driver.lookup(prompt + ref) == 0
        assert not snapshot(model, trial, 32, 35).count_nonzero().item()
        assert torch.equal(snapshot(model, promoted, 32, 35), staged)
        return True

    result = decoder.finish(trial, stopped=stop_after_promotion)
    assert result.reason == "cancelled" and not result.tokens and not result.keep
    assert not snapshot(model, promoted, 0, 35).count_nonzero().item()
    assert not snapshot(model, trial, 32, 35).count_nonzero().item()
    assert decoder.finish(trial) is None
    assert decoder.driver.lookup(prompt + ref) == 0
    assert drained(decoder)["cached"] == 0


def check_limits(decoder, prompt, ref):
    for budget in (1, 3):
        decoder.start(prompt, budget)
        trial = decoder.stage(ref[:4])
        assert trial.draft == tuple(ref[:budget - 1])
        result = decoder.finish(trial)
        assert result.tokens == tuple(ref[:budget]) and result.reason == "length"
        drained(decoder)

    # Choose a deterministic stop ID from the real continuation. Exercise
    # both a proposed stop and a target stop at a mismatch.
    assert ref[2] not in ref[:2]
    for proposal in (ref[:4], [*ref[:2], ref[0], ref[1]]):
        decoder.start(prompt, 6, eos=[ref[2]])
        trial = decoder.stage(proposal)
        assert ref[2] not in trial.draft
        result = decoder.finish(trial)
        assert result.tokens == tuple(ref[:2]) and result.reason == "stop", result
        assert result.keep == 33 and result.accepted == 2
        drained(decoder)


def check_ngram(decoder, prompt, ref):
    assert decoder.driver.flush()
    decoder.start(prompt, len(ref))
    output, rounds = [], []
    while decoder.remaining:
        trial = decoder.stage()
        assert len(trial.target) == len(trial.draft) + 1
        result = decoder.finish(trial)
        output.extend(result.tokens)
        rounds.append({"proposed": len(trial.draft), "accepted": result.accepted})
        assert output == ref[:len(output)], (output, ref, rounds)
    assert result.reason == "length" and output == ref
    assert any(r["accepted"] > 0 for r in rounds)
    assert drained(decoder)["cached"] == decoder.pool
    return rounds


@torch.inference_mode()
def check(model_dir, scheduler, spec):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    week = " Monday Tuesday Wednesday Thursday Friday Saturday Sunday"
    prompt = tokenizer.encode(week * 6, add_special_tokens=False)[:31]
    assert len(prompt) == 31
    model = Qwen(model_dir, num_pages=4, page_size=16)
    ref = greedy(model, scheduler, prompt, 18)
    with open_decoder(model, scheduler, spec) as decoder:
        check_rollback(decoder, prompt, ref)
        check_late_cancel(decoder, prompt, ref)
        check_limits(decoder, prompt, ref)
        rounds = check_ngram(decoder, prompt, ref)
    torch.cuda.synchronize()
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(),
        "greedy_ids": ref,
        "ngram_exact": True,
        "rounds": rounds,
        "forced_acceptance": [0, 2, 4],
        "budgets": [1, 3, 18],
        "stop_cases": 2,
        "stale_cancel_recovery": True,
        "physical_kv_checked": True,
        "cancel_after_promotion": True,
    }), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    check(*sys.argv[1:])
