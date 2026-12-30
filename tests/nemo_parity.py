"""Compare native Nemotron with cached Transformers BF16 on a local CUDA host.

Run python -B -m tests.nemo_parity --report parity.json with the pinned snapshot
already cached. Run python -B -m unittest tests.nemo_parity for CPU protocol checks.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from runtime.chat import WIDTH
from runtime.engine import Engine, LIBRARY, NEMOTRON


# Cover the page boundary, tiled experts and the maximum chat prefill.
# Fixed continuations keep incorrect predictions from changing later inputs.
PROMPTS = (
    (1, "1, 2, 3, 4, 5, 6"),
    (16, "The days of the week are Monday, Tuesday, Wednesday, Thursday, Friday, Saturday and Sunday. "
         "The first day of the week is Monday."),
    (33, "The capital of France is Paris. The capital of Italy is Rome. "
         "The capital of Germany is Berlin. The capital of Japan is Tokyo. "
         "The capital of Spain is Madrid. The capital of Canada is Ottawa."),
    (512, " ".join(f"The numbered card for shelf {i} is blue." for i in range(180))),
    (1024, " ".join(f"Row {i} lists three cities: Rome, Berlin and Paris." for i in range(140))),
)
DECODE = 4


def cases(tokenizer):
    result = []
    for length, text in PROMPTS:
        ids = tokenizer.encode(text, add_special_tokens=False)[:length + DECODE]
        if len(ids) != length + DECODE:
            raise RuntimeError(f"Short Nemotron test prompt for prefill {length}")
        result.append((ids[:length], ids[length:]))
    return result


def reference():
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.nemotron_h import modeling_nemotron_h

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8:
        raise RuntimeError("Nemotron parity requires SM80+ CUDA")
    name, revision = NEMOTRON
    directory = Path(snapshot_download(name, revision=revision, local_files_only=True))
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model, info = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation="eager", experts_implementation="eager",
        output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("Inconsistent Transformers Nemotron checkpoint")
    if model.config.model_type != "nemotron_h" or model.config.num_hidden_layers != 52:
        raise RuntimeError("Expected the 52-layer Nemotron-H checkpoint")
    if modeling_nemotron_h.is_fast_path_available:
        raise RuntimeError("Parity requires the Transformers torch_forward Mamba reference")
    model.eval().to("cuda")
    eos = model.generation_config.eos_token_id
    report = dict(model=name, revision=revision, mamba_reference="torch_forward",
                  directory=str(directory.resolve()),
                  transformers=transformers.__version__, torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(0), eos=eos if isinstance(eos, list) else [eos], cases=[])
    with torch.inference_mode():
        for prompt, forced in cases(tokenizer):
            cache = None
            steps = []
            for i, inputs in enumerate([prompt] + [[token] for token in forced]):
                result = model(input_ids=torch.tensor([inputs], device="cuda"), past_key_values=cache,
                               use_cache=True, logits_to_keep=1)
                cache = result.past_key_values
                end = len(prompt) + i
                if cache is None or cache.get_seq_length() != end:
                    raise RuntimeError(f"Incorrect reference cache length after {end} tokens")
                logits = result.logits[0, -1].float()
                if not torch.isfinite(logits).all().item():
                    raise RuntimeError(f"Nonfinite reference logits after {end} tokens")
                top = logits.topk(2).values
                steps.append(dict(end=end, token=logits.argmax().item(), gap=(top[0] - top[1]).item()))
            report["cases"].append(dict(prompt=prompt, forced=forced, steps=steps))
    return report


def plans(case):
    def row(start, inputs):
        pages = list(range((start + len(inputs) + WIDTH - 1) // WIDTH))
        return start, pages, inputs

    yield row(0, case["prompt"])
    for start, token in enumerate(case["forced"], len(case["prompt"])):
        yield row(start, [token])


def native_pair(engine, first, second):
    initial, restart = plans(first), plans(second)
    with closing(engine.steps(None, next(initial))) as stream:
        cold = [next(stream)]
        cold.extend(stream.send(row) for row in initial)
        repeated = [stream.send({"restart": next(restart)})]
        repeated.extend(stream.send(row) for row in restart)
        try:
            stream.send(None)
        except StopIteration:
            return cold, repeated
        raise RuntimeError("Native stream yielded after finish")


def compare(engine, report):
    if (engine.model_name, engine.revision) != (report["model"], report["revision"]):
        raise RuntimeError("Native and reference models differ")
    if str(engine.directory.resolve()) != report["directory"] or engine.eos != set(report["eos"]):
        raise RuntimeError("Native and reference snapshot or EOS IDs differ")
    traces = report["cases"]
    if cases(engine.tokenizer) != [(c["prompt"], c["forced"]) for c in traces]:
        raise RuntimeError("Native and reference tokenization differ")

    # Run each context once on a fresh stream and once after a different history.
    for first, second in zip(traces, traces[1:] + traces[:1], strict=True):
        first["cold"], second["restart"] = native_pair(engine, first, second)
    mismatches = report["mismatches"] = []
    for i, case in enumerate(traces):
        for phase in ("cold", "restart"):
            for step, token in zip(case["steps"], case[phase], strict=True):
                if token != step["token"]:
                    mismatches.append(dict(case=i, phase=phase, native=token, reference=step))
    report["predictions"] = sum(2 * len(c["steps"]) for c in traces)
    report["passed"] = not mismatches


def check(report):
    if sys.platform != "linux":
        raise RuntimeError("Run on Linux with the native CUDA executor and cached snapshot")
    if not LIBRARY.is_file():
        raise FileNotFoundError(f"Missing native executor library {LIBRARY}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    # Process exit releases the entire reference model and CUDA allocator
    # before Engine preloads the native checkpoint on the same device.
    report["stage"] = "reference"
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        report.update(pool.submit(reference).result())
    report["stage"] = "native"
    compare(Engine(hybrid=True), report)
    report["stage"] = "complete"


class TeacherForcing(unittest.TestCase):
    def test_predictions_do_not_drive_decode_or_restart(self):
        def steps(filename, row):
            self.assertIsNone(filename)
            self.assertEqual(row, (0, [0], list(range(16))))
            self.assertEqual((yield 900), (16, [0, 1], [27]))
            self.assertEqual((yield 901), (17, [0, 1], [28]))
            self.assertEqual((yield 902), {"restart": (0, [0], [43])})
            self.assertEqual((yield 903), (1, [0], [44]))
            self.assertIsNone((yield 904))

        first = dict(prompt=list(range(16)), forced=[27, 28])
        second = dict(prompt=[43], forced=[44])
        engine = SimpleNamespace(steps=steps)
        self.assertEqual(native_pair(engine, first, second), ([900, 901, 902], [903, 904]))

    def test_restart_only_mismatch_is_reported(self):
        def steps(filename, row):
            restarted = False
            while row is not None:
                if isinstance(row, dict):
                    row, restarted = row["restart"], True
                start, _, inputs = row
                end = start + len(inputs)
                row = yield 999 if restarted and end == 34 else end

        tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: list(range(1028)))
        engine = SimpleNamespace(model_name="test", revision="123", directory=Path.cwd(),
                                 eos={0}, tokenizer=tokenizer, steps=steps)
        report = dict(model="test", revision="123", directory=str(Path.cwd()), eos=[0], cases=[])
        for prompt, forced in cases(tokenizer):
            expected = [dict(end=n, token=n) for n in range(len(prompt), len(prompt) + len(forced) + 1)]
            report["cases"].append(dict(prompt=prompt, forced=forced, steps=expected))
        compare(engine, report)
        self.assertFalse(report["passed"])
        self.assertEqual(report["predictions"], 50)
        self.assertEqual(report["mismatches"], [
            dict(case=2, phase="restart", native=999, reference=dict(end=34, token=34)),
        ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = dict(stage="setup", passed=False)
    try:
        check(result)
    except Exception as error:
        result["error"] = repr(error)
        raise
    finally:
        payload = json.dumps(result, allow_nan=False)
        if args.report:
            args.report.write_text(payload + "\n")
        print(payload)
    if not result["passed"]:
        raise SystemExit("Native Nemotron token mismatch")
