"""Compare native paged MLA with full-history unabsorbed attention."""

import argparse
import json
import subprocess
import tempfile
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from tests.executor import executor_path
from tests.fixtures.driver import Driver
from tests.gpu_checks import gpu_report, require

DTYPE = torch.bfloat16
HEADS, LATENT, NOPE, ROPE, VALUE = 128, 512, 128, 64, 128
SEED = 20261226
PAGES, PAGE, CHUNK = 32, 16, 128
MAX_REL_L2 = 0.025
# V3 config_671B.json: (1 + 0.1 ln(40))² / sqrt(128 + 64).
REFERENCE_SCALE = 0.1352337788608801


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


def packed_command(worker, directory, name, tensors):
    save_file({k: v.cpu().contiguous() for k, v in tensors.items()},
              str(directory / "input.safetensors"))
    return ["env", f"SGL_PACKED_CASE={name}", f"SGL_PACKED_DIR={directory}",
            str(executor_path(worker)), "--probe", "packed"]


@contextmanager
def native_probe(worker, name, tensors):
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        cmd = packed_command(worker, directory, name, tensors)
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            def request(payload):
                print(json.dumps(payload), file=proc.stdin, flush=True)
                require(proc.stdout.readline() == "OK\n", f"native {name} slice failed")

            try:
                yield request, directory
                proc.stdin.close()
                require(proc.wait(timeout=30) == 0, f"native {name} slice failed on close")
            finally:
                if proc.poll() is None:
                    proc.kill()


def result(directory, name, shape, dtype=DTYPE):
    data = bytearray((directory / name).read_bytes())
    return torch.frombuffer(data, dtype=dtype).reshape(shape).cuda()


class Trial:
    def __init__(self, driver, report):
        self.driver, self.report = driver, report
        self.ticket = 0
        self.query = torch.randn(512, HEADS, NOPE + ROPE, device="cuda").to(DTYPE)
        self.kv = torch.randn(512, LATENT + ROPE, device="cuda").to(DTYPE)
        self.weight = (torch.randn(HEADS * (NOPE + VALUE), LATENT, device="cuda")
                       * LATENT**-0.5).to(DTYPE)
        self.shadow = torch.full((PAGES, PAGE, 576), torch.nan, dtype=DTYPE, device="cuda")

    def execute(self, rows, histories):
        self.request([asdict(r) for r in rows])
        count = sum(len(row.tokens) for row in rows)
        latent = result(self.directory, "latent", (count, HEADS, LATENT))
        values = result(self.directory, "values", (count, HEADS, VALUE))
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
            # Independent check of the executor's synthetic proxy ID.
            tokens.append(256 + values[end - 1, 0].argmax().item())
            offset = end
            for start, page in enumerate(row.pages):
                span = history[start * PAGE:(start + 1) * PAGE]
                self.shadow[page, :len(span)] = self.kv[span]
        cache = result(self.directory, "cache", self.shadow.shape)
        torch.testing.assert_close(cache, self.shadow, rtol=0, atol=0, equal_nan=True)
        torch.cuda.synchronize()
        self.report["plans"].append({"rows": [asdict(row) for row in rows],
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
            expected = self.execute(rows, histories)
            tokens = json.loads((self.directory / "proxy.json").read_text())
            require(tokens == expected, "wrong native proxy IDs")
            events = self.driver.complete(rows, tokens)
            for event, token in zip(events, tokens, strict=True):
                require(event.token == (None if step < prefill - 1 else token), "wrong publication")
                require(event.finished == (step == prefill + 1), "wrong retirement")
                last[event.rid] = token
        return histories, rows


def exercise(trial):
    driver, report = trial.driver, trial.report
    prefix = list(range(CHUNK))
    histories, cold = trial.run({1: prefix + list(range(128, 158))}, [])
    # Reuse a full page whose last two slots were produced during decode.
    _, resumed = trial.run({2: histories[1] + [229, 230]}, cold[0].pages)
    # Poison the retired continuation's private, incomplete page before reuse.
    released = resumed[0].pages[-1]
    trial.request({"clear": released})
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
    parser.add_argument("--worker")
    parser.add_argument("--out", type=Path, default=Path("results/mla.json"))
    args = parser.parse_args()
    report = {
        "passed": False, "seed": SEED, "torch": torch.__version__, "cuda": torch.version.cuda,
        "backend": "native", "plans": [],
        "scope": "Synthetic post-RoPE projections, V3 BF16 attention only, proxy token IDs",
        "geometry": {"heads": HEADS, "tp": 1, "nope": NOPE, "rope": ROPE, "latent": LATENT,
                     "value": VALUE, "scale": REFERENCE_SCALE, "pages": PAGES, "page_size": PAGE,
                     "chunk": CHUNK, "dtype": str(DTYPE), "max_query_rel_l2": MAX_REL_L2},
    }
    with gpu_report(args.out, report):
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
        report["gpu"] = torch.cuda.get_device_name(0)
        report["capability"] = torch.cuda.get_device_capability(0)
        torch.manual_seed(SEED)
        torch.backends.cuda.matmul.allow_tf32 = False
        with closing(Driver(args.binary, PAGES, PAGE, 2, CHUNK)) as driver:
            trial = Trial(driver, report)
            tensors = {"query": trial.query, "kv": trial.kv, "kv_b_proj.weight": trial.weight}
            with native_probe(args.worker, "post-rope", tensors) as (trial.request, trial.directory):
                exercise(trial)


if __name__ == "__main__":
    main()
