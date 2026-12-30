"""Rattle GQA replay with independent dense PyTorch comparisons."""

import argparse
import json
import math
import subprocess
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F

from tests.executor import executor_path
from tests.fixtures.driver import Driver
from tests.gpu_checks import gpu_report, require

DTYPE = torch.bfloat16
HEAD_DIM = 128


@dataclass(frozen=True)
class Geometry:
    hidden: int
    heads: int
    kv_heads: int
    qk_norm: Literal["per_head", "per_layer"]
    rotary_dim: int
    theta: float
    eps: float
    max_context: int
    qkv_bias: bool = False

    def __post_init__(self):
        if min(self.hidden, self.kv_heads, self.heads, self.max_context) <= 0:
            raise ValueError("empty GQA dimension")
        if self.heads % self.kv_heads or self.rotary_dim not in (64, 128):
            raise ValueError("invalid GQA group or rotary width")
        if self.qk_norm not in ("per_head", "per_layer"):
            raise ValueError("invalid QK normalization axis")
        if not all(math.isfinite(x) and x > 0 for x in (self.theta, self.eps)):
            raise ValueError("invalid RoPE base or RMS epsilon")


@dataclass(frozen=True)
class Weights:
    qkv: torch.Tensor
    out: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    bias: torch.Tensor | None = None


PAGES, PAGE, CHUNK, SEED = 32, 16, 128, 20261226
MAX_ERROR = 0.025
MODELS = {
    "Qwen/Qwen3-30B-A3B": ("ad44e777bcd18fa416d9da3bd8f70d33ebb85d39",
                           Geometry(2048, 32, 4, "per_head", 128, 1e6, 1e-6, 40960)),
    "Qwen/Qwen3-235B-A22B": ("8efa61729e24bd65b1d152b5ab5409052aa80e65",
                             Geometry(4096, 64, 4, "per_head", 128, 1e6, 1e-6, 40960)),
    "MiniMaxAI/MiniMax-M2.5": ("36f171c15db66576b4b40a4011eb77fe9ac770c2",
                               Geometry(3072, 48, 8, "per_layer", 64, 5e6, 1e-6, 196608)),
    "zai-org/GLM-4.7": ("602d01efcdd332c5238ca4bcede555defbe83eb7",
                        Geometry(5120, 96, 8, "per_head", 64, 1e6, 1e-5, 202752, True)),
}


def check_config(name, cfg):
    # Fields extracted directly from the four config.json revisions above.
    raw = json.loads(Path(__file__).with_name("gqa_configs.json").read_text())[name.split("/")[-1]]
    head = raw["head_dim"]
    rotary = raw.get("rotary_dim", head * raw.get("partial_rotary_factor", 1))
    require(head == HEAD_DIM and raw.get("use_qk_norm", True), "unexpected QK layout")
    expected = Geometry(raw["hidden_size"], raw["num_attention_heads"], raw["num_key_value_heads"],
                        raw.get("qk_norm_type", "per_head"), rotary, raw["rope_theta"],
                        raw["rms_norm_eps"], raw["max_position_embeddings"], raw.get("attention_bias", False))
    require(cfg == expected, f"geometry drift for {name}")


def fixtures(cfg):
    def sample(*sizes, scale=1., offset=0.):
        return torch.randn(*sizes, device="cuda").mul_(scale).add_(offset).to(DTYPE)

    q, k = cfg.heads * 128, cfg.kv_heads * 128
    nq, nk = (q, k) if cfg.qk_norm == "per_layer" else (128, 128)
    inputs = sample(512, cfg.hidden)
    weights = Weights(
        sample(q + 2 * k, cfg.hidden, scale=cfg.hidden**-0.5),
        sample(cfg.hidden, q, scale=q**-0.5),
        sample(nq, scale=0.15, offset=1.), sample(nk, scale=0.15, offset=1.),
        sample(q + 2 * k, scale=0.25) if cfg.qkv_bias else None,
    )
    # A near-zero first row makes the epsilon visible in the cached keys.
    inputs[0].mul_(0.001)
    if weights.bias is not None:
        weights.bias[:q + k].mul_(0.001)
    return inputs, weights


def dense(cfg, weights, history, count):
    """Unpaged FP32 oracle. Separate projections and explicit split-half RoPE."""
    n = len(history)
    positions = torch.arange(n, device=history.device)
    freqs = cfg.theta ** (-torch.arange(0, cfg.rotary_dim, 2, device=history.device) / cfg.rotary_dim)
    angles = positions[:, None, None] * freqs
    sizes = [cfg.heads * 128, cfg.kv_heads * 128, cfg.kv_heads * 128]
    bias = weights.bias.float().split(sizes) if weights.bias is not None else [None] * 3
    q, k, v = [F.linear(history.float(), w.float(), b)
               for w, b in zip(weights.qkv.split(sizes), bias, strict=True)]

    def normalize_rotate(x, gain):
        x = x.reshape(n, -1, 128)
        axes = (-2, -1) if cfg.qk_norm == "per_layer" else (-1,)
        x = x * torch.rsqrt(x.square().mean(axes, keepdim=True) + cfg.eps)
        x = x * gain.float().view(-1, 128)
        a, b = x[..., :cfg.rotary_dim].chunk(2, -1)
        return torch.cat((a * angles.cos() - b * angles.sin(),
                          b * angles.cos() + a * angles.sin(), x[..., cfg.rotary_dim:]), -1)

    q = normalize_rotate(q, weights.q_norm)[-count:]
    k = normalize_rotate(k, weights.k_norm)
    v = v.reshape(n, -1, 128)
    repeats = cfg.heads // cfg.kv_heads
    scores = torch.einsum("thd,shd->ths", q, k.repeat_interleave(repeats, dim=1)) * 128**-0.5
    future = positions[None, None, :] > positions[-count:, None, None]
    probs = scores.masked_fill(future, -torch.inf).softmax(-1)
    context = torch.einsum("ths,shd->thd", probs, v.repeat_interleave(repeats, dim=1))
    return F.linear(context.flatten(1), weights.out.float()), context, k, v


def compare(name, actual, expected):
    require(actual.is_cuda and actual.dtype == DTYPE and actual.shape == expected.shape,
            f"wrong {name} device, dtype or shape")
    diff = actual.float() - expected
    rel = diff.flatten(1).norm(dim=1) / expected.flatten(1).norm(dim=1)
    worst = rel.max().item()
    require(worst <= MAX_ERROR, f"{name} max row relative L2 {worst} > {MAX_ERROR}")
    return {"max_row_rel_l2": worst, "max_abs": diff.abs().max().item()}


@contextmanager
def native_probe(executor, name, tensors):
    """One fixture, then each scheduler plan. No cache tensors go back to Rust."""
    cmd = [str(executor_path(executor)), "--probe", "linear"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        proc.stdin.write((json.dumps({"model": name}) + "\n").encode())
        for key, tensor in tensors:
            dtype = torch.float32 if key.endswith((".log_a", ".bias")) else DTYPE
            require(tensor.dtype == dtype, f"bad {key} fixture dtype")
            header = [key, list(tensor.shape), tensor.element_size()]
            proc.stdin.write((json.dumps(header) + "\n").encode())
            data = tensor.contiguous().view(torch.uint8).cpu().numpy()
            proc.stdin.write(memoryview(data).cast("B"))
            del data
        proc.stdin.flush()
        yield proc
        proc.stdin.close()
        require(proc.wait(timeout=30) == 0, f"linear probe exited {proc.returncode}")


def identity(tokens, pages):
    return tuple(tokens), tuple(pages[:(len(tokens) + PAGE - 1) // PAGE])


def probe_batch(proc, rows, histories, tickets, shapes):
    requests = []
    for row in rows:
        prefix = histories[row.rid][:row.start]
        prior = tickets[identity(prefix, row.pages)] if prefix else 0
        requests.append(dict(asdict(row), prefix=prefix, prior=prior))
    proc.stdin.write((json.dumps(requests) + "\n").encode())
    proc.stdin.flush()
    line = proc.stdout.readline()
    require(line, f"linear probe closed its output ({proc.poll()})")
    reply = json.loads(line)
    require(len(reply["ids"]) == len(rows), "incomplete predictions")
    outputs = {}
    for key, size in reply["tensors"]:
        require(key in shapes and key not in outputs, f"unexpected {key}")
        dtype = torch.float32 if key.endswith(".state") else DTYPE
        host = torch.empty(shapes[key], dtype=dtype, device="cpu")
        require(size == host.nbytes, f"wrong {key} size")
        dst = memoryview(host.view(torch.uint8).numpy()).cast("B")
        require(proc.stdout.readinto(dst) == size, f"truncated {key} readback")
        outputs[key] = host.cuda()
    require(outputs.keys() == shapes.keys(), "incomplete diagnostic tensors")
    for row in rows:
        tickets[identity(histories[row.rid], row.pages)] = row.ticket
    return reply["ids"], outputs


def check_cache(rows, before, current):
    unchanged = torch.ones(current.shape[1:3], dtype=torch.bool, device=current.device)
    for row in rows:
        for p in range(row.start, row.start + len(row.tokens)):
            unchanged[row.pages[p // PAGE], p % PAGE] = False
    torch.testing.assert_close(current[:, unchanged], before[:, unchanged],
                               rtol=0, atol=0, equal_nan=True)


def exercise(driver, proc, cfg, inputs, weights, report):
    cache_shape = (2, PAGES, PAGE, cfg.kv_heads, HEAD_DIM)
    cache = inputs.new_full(cache_shape, torch.nan)
    tickets = {}
    ticket = 0

    def wave(label, prompts, prefix_pages):
        nonlocal ticket, cache
        hit = len(prefix_pages) * PAGE
        history = {rid: prompt[:hit] for rid, prompt in prompts.items()}
        for rid, prompt in prompts.items():
            require(driver.lookup(prompt) == hit, "unexpected prefix length")
            require(driver.submit(rid, prompt, 3), "admission rejected")
        prefill = max((len(p) - hit + CHUNK - 1) // CHUNK for p in prompts.values())
        last = {}
        for index in range(prefill + 2):
            rows = driver.plan()
            require([r.rid for r in rows] == list(prompts), "unexpected batch")
            for row in rows:
                rid, start = row.rid, len(history[row.rid])
                expected = prompts[rid][start:start + CHUNK] if index < prefill else [last[rid]]
                ticket += 1
                require(row.ticket == ticket and row.start == start and row.tokens == expected,
                        "input or ticket mismatch")
                require(row.pages[:len(prefix_pages)] == prefix_pages, "prefix remapped")
                if len(rows) > 1:
                    require(any(b != a + 1 for a, b in zip(row.pages, row.pages[1:])),
                            "expected a discontiguous prefix fork")
                history[rid].extend(expected)
            step = {"wave": label, "phase": "prefill" if index < prefill else "decode",
                    "rows": [asdict(r) for r in rows]}
            report["steps"].append(step)
            n = sum(len(r.tokens) for r in rows)
            shapes = {"cache": cache_shape, "context": (n, cfg.heads, HEAD_DIM),
                      "output": (n, cfg.hidden)}
            tokens, values = probe_batch(proc, rows, history, tickets, shapes)
            check_cache(rows, cache, values["cache"])
            cache = values["cache"]
            step["errors"] = []
            offset = 0
            for row, token in zip(rows, tokens, strict=True):
                ids, count = history[row.rid], len(row.tokens)
                ref, ref_ctx, k, v = dense(cfg, weights, inputs[ids], count)
                end = offset + count
                # Read each logical page independently of the kernel's slot calculation.
                keys, vals = cache[:, row.pages].flatten(1, 2)[:, :len(ids)]
                step["errors"].append({
                    "out": compare("output", values["output"][offset:end], ref),
                    "context": compare("attention", values["context"][offset:end], ref_ctx),
                    "keys": compare("keys", keys, k), "values": compare("values", vals, v),
                })
                proxy = 256 + int(values["output"][end - 1, :256].argmax())
                require(token == proxy, "wrong proxy prediction")
                offset = end
            step["proxy_ids"] = tokens
            for event, token in zip(driver.complete(rows, tokens), tokens, strict=True):
                require(event.token == (None if index < prefill - 1 else token), "wrong publication")
                require(event.finished == (index == prefill + 1), "wrong retirement")
                last[event.rid] = token
        return history, rows

    prefix = list(range(CHUNK))
    histories, cold = wave("cold", {1: list(range(158))}, [])
    # The last page includes two KV slots filled during decode.
    wave("resume", {2: histories[1] + [229, 230]}, cold[0].pages)
    wave("fork", {3: prefix + list(range(160, 179)), 4: prefix + list(range(192, 223))},
         cold[0].pages[:CHUNK // PAGE])
    report["scheduler"] = stats = driver.stats()
    require(stats["hits"] == 160 + 2 * CHUNK, "wrong prefix accounting")
    require(all(stats[k] == 0 for k in ("active", "waiting", "pinned", "committed")),
            "scheduler did not drain")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default="./sgl")
    parser.add_argument("--executor")
    parser.add_argument("--out", type=Path, default=Path("results/gqa.json"))
    parser.add_argument("--model", choices=MODELS, action="append")
    args = parser.parse_args()
    report = {
        "passed": False, "seed": SEED, "torch": torch.__version__, "cuda": torch.version.cuda,
        "backend": "sgl-executor --probe linear", "runs": [],
        "scope": "One synthetic TP1 BF16 attention block per geometry. Proxy IDs. No FP8 or LM.",
        "head_dim": HEAD_DIM, "pages": PAGES, "page_size": PAGE, "chunk": CHUNK,
        "max_row_rel_l2": MAX_ERROR,
    }
    with gpu_report(args.out, report):
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
        report["gpu"] = torch.cuda.get_device_name()
        report["capability"] = torch.cuda.get_device_capability()
        torch.backends.cuda.matmul.allow_tf32 = False
        for name in args.model or MODELS:
            revision, cfg = MODELS[name]
            check_config(name, cfg)
            torch.manual_seed(SEED)
            run = {"name": name, "revision": revision, "geometry": asdict(cfg), "steps": []}
            report["runs"].append(run)
            inputs, w = fixtures(cfg)
            tensors = [("embedding", inputs), ("qkv", w.qkv), ("out", w.out),
                       ("q_norm", w.q_norm), ("k_norm", w.k_norm)]
            if w.bias is not None:
                tensors.append(("bias", w.bias))
            with native_probe(args.executor, name, tensors) as proc, \
                    closing(Driver(args.binary, PAGES, PAGE, 2, CHUNK)) as driver:
                exercise(driver, proc, cfg, inputs, w, run)
            run["passed"] = True


if __name__ == "__main__":
    main()
