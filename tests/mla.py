"""Synthetic V3 attention slice, real single-GPU FA2 and Rattle scheduler."""

import argparse
import json
import tempfile
from contextlib import closing
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from serving.driver import Driver
from serving.mla import DTYPE, HEADS, LATENT, NOPE, ROPE, SCALE, VALUE, PagedMLA

SEED = 20261226
PAGES, PAGE, CHUNK = 32, 16, 128
MAX_REL_L2 = 0.025
# V3 config_671B.json: (1 + 0.1 ln(40))² / sqrt(128 + 64).
REFERENCE_SCALE = 0.1352337788608801


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def dense(query, packed_kv, wkv_b):
    """Recompute unabsorbed keys and values from the entire logical history."""
    ckv, kpe = packed_kv.float().split((LATENT, ROPE), -1)
    kv = F.linear(ckv, wkv_b.float()).view(-1, HEADS, NOPE + VALUE)
    key, value = kv.split((NOPE, VALUE), -1)
    q, qpe = query.float().split((NOPE, ROPE), -1)
    scores = torch.einsum("thd,shd->ths", q, key) + torch.einsum("thr,sr->ths", qpe, kpe)
    end = len(ckv)
    pos = torch.arange(end, device=query.device)
    future = pos[None, None, :] > pos[-len(q):, None, None]
    prob = (scores * REFERENCE_SCALE).masked_fill(future, -torch.inf).softmax(-1)
    return torch.einsum("ths,sc->thc", prob, ckv), torch.einsum("ths,shd->thd", prob, value)


def compare(name, actual, expected):
    require(actual.shape == expected.shape and actual.dtype == DTYPE and actual.is_cuda,
            f"bad {name} shape, dtype or device")
    diff = actual.float() - expected
    relative = diff.flatten(1).norm(dim=1) / expected.flatten(1).norm(dim=1)
    worst = relative.max().item()
    require(worst <= MAX_REL_L2, f"{name} worst query relative L2 {worst} > {MAX_REL_L2}")
    return {"max_query_rel_l2": worst, "max_abs": diff.abs().max().item()}


def launch(prof):
    with tempfile.TemporaryDirectory() as directory:
        trace = Path(directory) / "mla.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    mla = [e for e in kernels if "BatchMLAPagedAttentionKernel" in e["name"]]
    require(len(mla) == 1, f"expected one FA2 MLA launch, got {len(mla)} of {len(kernels)} kernels")
    event, args = mla[0], mla[0]["args"]
    # v0.5.3 attention/scheduler.cuh MLAPlan and attention/mla.cuh.
    # Even single-token decode packs 128 heads, exceeding the 64-head cutoff.
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    grid, block = args.get("grid"), args.get("block")
    require(grid == [2, sm_count // 2, 1] and block == [32, 4, 2],
            f"unexpected FA2 launch grid={grid}, block={block}, SMs={sm_count}")
    return {"name": event["name"], "grid": grid, "block": block}


class Trial:
    def __init__(self, driver, report):
        self.driver, self.report = driver, report
        self.ticket = 0
        self.query = torch.randn(512, HEADS, NOPE + ROPE, device="cuda").to(DTYPE)
        self.kv = torch.randn(512, LATENT + ROPE, device="cuda").to(DTYPE)
        self.weight = (torch.randn(HEADS * (NOPE + VALUE), LATENT, device="cuda")
                       * LATENT**-0.5).to(DTYPE)
        self.layer = PagedMLA(self.weight, PAGES, PAGE)
        self.layer.cache.fill_(torch.nan)
        self.shadow = self.layer.cache.clone()

    def execute(self, rows, histories):
        ids = [token for row in rows for token in row.tokens]
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            latent, values = self.layer.forward(rows, self.query[ids], self.kv[ids])
            torch.cuda.synchronize()
        evidence = launch(prof)
        metrics, tokens = [], []
        offset = 0
        for row in rows:
            history = histories[row.rid]
            end = offset + len(row.tokens)
            target = dense(self.query[row.tokens], self.kv[history], self.weight)
            metrics.append({
                "latent": compare("latent", latent[offset:end], target[0]),
                "values": compare("values", values[offset:end], target[1]),
            })
            # Feed a deterministic proxy ID back to the scheduler. There is no LM head.
            tokens.append(256 + values[end - 1, 0].argmax().item())
            offset = end
            for start, page in enumerate(row.pages):
                span = history[start * PAGE:(start + 1) * PAGE]
                self.shadow[page, :len(span)] = self.kv[span]
        torch.testing.assert_close(self.layer.cache, self.shadow, rtol=0, atol=0, equal_nan=True)
        torch.cuda.synchronize()
        self.report["plans"].append({"rows": [asdict(row) for row in rows], "launch": evidence,
                                     "errors": metrics, "proxy_ids": tokens})
        return tokens

    def run(self, prompts, prefix_pages):
        hit = len(prefix_pages) * PAGE
        histories = {rid: prompt[:hit] for rid, prompt in prompts.items()}
        for rid, prompt in prompts.items():
            require(self.driver.lookup(prompt) == hit, "unexpected cached extent")
            require(self.driver.submit(rid, prompt, 3), "admission failed")
        # The cold wave needs two prefill chunks. Each wave includes two decode steps.
        prefill = max((len(p) - hit + CHUNK - 1) // CHUNK for p in prompts.values())
        last = {}
        for step in range(prefill + 2):
            rows = self.driver.plan()
            require([r.rid for r in rows] == list(prompts), "wrong scheduled requests")
            for row in rows:
                rid = row.rid
                start = len(histories[rid])
                expected = prompts[rid][start:start + CHUNK] if step < prefill else [last[rid]]
                self.ticket += 1
                require(row.ticket == self.ticket and row.start == start and row.tokens == expected,
                        f"wrong input or stale ticket for {rid}")
                require(row.pages[:len(prefix_pages)] == prefix_pages, "prefix remapped")
                if len(rows) > 1:
                    require(any(b != a + 1 for a, b in zip(row.pages, row.pages[1:])),
                            "missing noncontiguous fork")
                histories[rid].extend(expected)
            tokens = self.execute(rows, histories)
            events = self.driver.complete(rows, tokens)
            for event, token in zip(events, tokens, strict=True):
                require(event.token == (None if step < prefill - 1 else token), "wrong publication")
                require(event.finished == (step == prefill + 1), "wrong retirement")
                last[event.rid] = token
        return histories, rows


def exercise(driver, report):
    trial = Trial(driver, report)
    prefix = list(range(CHUNK))
    histories, cold = trial.run({1: prefix + list(range(128, 158))}, [])
    # Reuse a full page whose last two slots were produced during decode.
    _, resumed = trial.run({2: histories[1] + [229, 230]}, cold[0].pages)
    # Poison the retired continuation's private, incomplete page before reuse.
    released = resumed[0].pages[-1]
    trial.layer.cache[released].fill_(torch.nan)
    trial.shadow[released].fill_(torch.nan)
    trial.run({3: prefix + list(range(160, 179)), 4: prefix + list(range(192, 223))},
              cold[0].pages[:CHUNK // PAGE])
    stats = driver.stats()
    report["scheduler"] = stats
    require(stats["hits"] == 160 + 2 * CHUNK, "wrong prefix accounting")
    require(all(stats[k] == 0 for k in ("active", "waiting", "pinned", "committed")),
            "scheduler failed to drain")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="./sgl")
    parser.add_argument("--out", type=Path, default=Path("results/mla.json"))
    args = parser.parse_args()
    report = {
        "passed": False, "seed": SEED, "torch": torch.__version__, "cuda": torch.version.cuda,
        "flashinfer": version("flashinfer-python"), "backend": "fa2", "plans": [],
        "scope": "Synthetic post-RoPE projections, V3 BF16 attention only, proxy token IDs",
        "geometry": {"heads": HEADS, "tp": 1, "nope": NOPE, "rope": ROPE, "latent": LATENT,
                     "value": VALUE, "scale": SCALE, "pages": PAGES, "page_size": PAGE,
                     "chunk": CHUNK, "dtype": str(DTYPE), "max_query_rel_l2": MAX_REL_L2},
    }
    try:
        require((HEADS, NOPE, ROPE, LATENT, VALUE) == (128, 128, 64, 512, 128),
                "expected TP1 DeepSeek-V3 attention geometry")
        require(abs(SCALE - REFERENCE_SCALE) < 1e-14, "wrong V3 attention scale")
        require(report["flashinfer"].split("+")[0] == "0.5.3", "requires FlashInfer 0.5.3")
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
        report["gpu"] = torch.cuda.get_device_name(0)
        report["capability"] = torch.cuda.get_device_capability(0)
        torch.manual_seed(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        with closing(Driver(args.binary, PAGES, PAGE, 2, CHUNK)) as driver:
            exercise(driver, report)
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
