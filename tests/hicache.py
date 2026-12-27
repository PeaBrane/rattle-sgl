"""CUDA integration test. Run python -m tests.hicache MODEL_DIR ./sgl ./hicache."""

import json
import sys
import time
from contextlib import closing
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from protocols.hicache.adapter import HiCache
from serving.driver import Driver
from serving.hicache import TieredQwen
from serving.qwen import Qwen


WIDTH = 16
GPU_PAGES = 8
CPU_PAGES = 3


def drain(cache):
    deadline = time.monotonic() + 10
    events = []
    while cache.pending:
        events.extend(cache.poll())
        if time.monotonic() > deadline:
            raise TimeoutError("HiCache event polling timed out")
        time.sleep(0)
    return events


def poison(cache):
    assert cache.flush_gpu()
    stats = cache.driver.stats()
    assert stats["free"] == GPU_PAGES and stats["cached"] == stats["pinned"] == 0
    assert not cache.gpu
    with torch.cuda.stream(cache.model.stream):
        for layer in cache.model.layers:
            for kv in layer.cache:
                kv.fill_(float("nan"))


def cold(model, driver, prompt, limit):
    assert driver.submit(1, prompt, limit)
    tokens, logits = [], []
    for _ in range(len(prompt) + limit):
        rows = driver.plan()
        event, = driver.complete(rows, model.forward(rows))
        if event.token is not None:
            tokens.append(event.token)
            logits.append(model.last_logits.float().cpu())
        if event.finished:
            assert len(tokens) == limit and driver.flush()
            return tokens, torch.cat(logits)
    raise AssertionError("cold run did not finish")


def generate(cache, prompt, limit, stale=None):
    assert cache.submit(1, prompt, limit)
    tokens, logits, loads, spills = [], [], 0, 0
    for _ in range(len(prompt) + limit):
        events = cache.step()
        for op in cache.pending.values():
            if op.restore:
                loads += 1
                assert cache.model.last_logits is None
                assert not cache.control.pin(op.gpu, op.image.key)
                if stale is not None:
                    old, generation = stale
                    assert op.gpu == old.gpu and op.ticket != old.ticket
                    before = cache.control.state("gpu", op.gpu)
                    assert before.generation > generation
                    assert not cache.cancel_copy(old.ticket)
                    assert not cache.control.complete(old.ticket, True)
                    assert cache.control.state("gpu", op.gpu) == before
                    stale = None
            else:
                spills += 1
        event, = events + drain(cache)
        if event.token is not None:
            tokens.append(event.token)
            logits.append(cache.model.last_logits.float().cpu())
        if event.finished:
            assert event.reason == "length" and len(tokens) == limit and stale is None
            return tokens, torch.cat(logits), loads, spills
    raise AssertionError("tiered run did not finish")


def race(cache, prompt, other):
    assert cache.submit(1, prompt, 1) and cache.submit(2, other, 1)
    # Hold both copy streams behind the same GPU event, leaving compute free.
    blocker = torch.cuda.Stream()
    gate = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(blocker):
        torch.cuda._sleep(300_000_000)
        gate.record()
    cache.load.wait_event(gate)
    cache.spill.wait_event(gate)
    assert cache.step() == []
    assert not gate.query() and cache.poll() == []
    load, spill = sorted(cache.pending.values(), key=lambda op: not op.restore)
    assert load.restore and not spill.restore and load.cpu != spill.cpu
    control = cache.control
    generation = control.state("gpu", load.gpu).generation
    assert not control.pin(load.gpu, load.image.key)
    assert not control.restore(spill.cpu, GPU_PAGES - 1, spill.image.key)
    assert not control.evict("cpu", load.cpu, load.image.key)
    assert not control.evict("gpu", spill.gpu, spill.image.key)
    assert not cache.flush_gpu()
    for op in (load, spill):
        assert cache.cancel_copy(op.ticket)
        assert not cache.cancel_copy(op.ticket)
    assert not cache.submit(1, prompt, 1)
    assert cache.driver.stats()["pinned"] == 2
    assert cache.poll() == []
    try:
        cache.step()
    except RuntimeError as exc:
        assert "outstanding" in str(exc)
    else:
        raise AssertionError("new plan issued before cancelled DMA drained")
    events = drain(cache)
    assert sorted(event.rid for event in events) == [1, 2]
    assert all(event.reason == "cancelled" and event.token is None for event in events)
    assert cache.driver.stats()["free"] == GPU_PAGES
    assert control.state("gpu", load.gpu).mode == "free"
    assert control.state("cpu", spill.cpu).mode == "free"
    assert cache.cpu[load.cpu] == load.image and spill.cpu not in cache.cpu
    start = max(gate.elapsed_time(op.start) for op in (load, spill))
    end = min(gate.elapsed_time(op.done) for op in (load, spill))
    return (load, generation), {
        "both_pending_while_cancelled": True,
        "h2d_ms": load.start.elapsed_time(load.done),
        "d2h_ms": spill.start.elapsed_time(spill.done),
        "stream_interval_overlap_ms": max(0.0, end - start),
    }


def failed_copy(cache, prompt, restore):
    def partial(op):
        gpu = cache.model.layers[0].cache[0][op.gpu]
        cpu = cache.host[op.cpu, 0, 0]
        target, source = (gpu, cpu) if op.restore else (cpu, gpu)
        target.copy_(source, non_blocking=True)
        raise RuntimeError("injected partial copy")

    assert cache.submit(1, prompt, 1)
    cache.last_error = None
    with patch.object(cache, "_copy_page", partial):
        assert cache.step() == []
    op, = cache.pending.values()
    assert op.restore == restore and op.cancelled and cache.last_error == "injected partial copy"
    event, = drain(cache)
    assert event.reason == "cancelled" and event.token is None
    assert cache.control.state("gpu", op.gpu).mode == "free"
    assert cache.control.state("cpu", op.cpu).mode == ("ready" if restore else "free")
    assert cache.driver.lookup(prompt) == 0
    assert not cache.control.complete(op.ticket, True)


@torch.inference_mode()
def check(model_dir, scheduler, protocol):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prefix = encode("The following cities are national capitals. Paris is in France. " * 5)[:32]
    prompt = prefix + encode(" Berlin is in Germany. Tokyo is in")
    other = [prefix[0] + 1] + prompt[1:]
    assert len(prefix) == 32 and 32 < len(prompt) < 45
    model = Qwen(model_dir, GPU_PAGES, WIDTH)
    with closing(Driver(scheduler, GPU_PAGES, WIDTH, 2, WIDTH)) as driver, HiCache(
        protocol, GPU_PAGES, CPU_PAGES
    ) as control:
        expected, reference = cold(model, driver, prompt, 4)
        cache = TieredQwen(model, driver, control, CPU_PAGES)
        assert cache.host.is_pinned() and cache.load != cache.spill
        _, _, loads, spills = generate(cache, prefix + encode(" London"), 1)
        assert (loads, spills) == (0, 2) and driver.lookup(prompt) == 32
        poison(cache)
        _, aligned, loads, spills = generate(cache, prefix[:WIDTH], 1)
        assert (loads, spills) == (0, 0) and torch.isfinite(aligned).all()
        poison(cache)
        stale, timing = race(cache, prompt, other)
        poison(cache)
        failed_copy(cache, prompt, True)
        failed_copy(cache, other, False)
        poison(cache)
        actual, logits, loads, spills = generate(cache, prompt, 4, stale)
        assert (loads, spills) == (2, 0) and driver.lookup(prompt) == 32
        assert torch.isfinite(logits).all() and actual == expected
        torch.testing.assert_close(logits, reference, rtol=0, atol=0)
        assert model.decode[1].graph is not None
        warm, warm_logits, loads, spills = generate(cache, prompt, 4)
        assert warm == actual and (loads, spills) == (0, 0)
        torch.testing.assert_close(warm_logits, reference, rtol=0, atol=0)
        assert driver.stats()["hits"] == 32
        poison(cache)
        # The second page has identical token IDs but a different parent.
        _, _, loads, spills = generate(cache, other, 1)
        assert (loads, spills) == (0, 2) and len(cache.cpu) == CPU_PAGES
        torch.cuda.synchronize()
        print(json.dumps({
            "device": torch.cuda.get_device_name(),
            "page_size": WIDTH,
            "bytes_per_page": cache.host[0].numel() * cache.host.element_size(),
            "gpu_pages_returned": GPU_PAGES,
            "restored_tokens": len(prefix),
            "greedy": actual,
            "max_abs_logit_error": (logits - reference).abs().max().item(),
            "logits_compared": logits.numel(),
            "gpu_hit_tokens": 32,
            "cancelled_transfers": 2,
            "partial_failures": 2,
            "stale_rejected": True,
            "different_parent_hits": loads,
            **timing,
        }), flush=True)


if __name__ == "__main__":
    check(*sys.argv[1:])
