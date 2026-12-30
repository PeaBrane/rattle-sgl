"""One synchronous Rust executor client, locally and under GPU grants."""
import ctypes as c
import json
from pathlib import Path
import site

from . import webtool
from .chat import CLOSE_THINK, PAGES, WIDTH

QWEN = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
NEMOTRON = ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
            "bf77c3174f68ad409e1c2aa60daeb46e32d1c606")
LIBRARY = Path(__file__).resolve().parents[1] / "native/executor/target/release/libsgl_executor.so"


def _library(path):
    lib = c.CDLL(str(path))
    for fn in (lib.sgl_open, lib.sgl_step):
        fn.argtypes = [c.c_char_p]
        fn.restype = c.c_int
    lib.sgl_close.argtypes = [c.c_int]
    lib.sgl_close.restype = c.c_int
    lib.sgl_error.argtypes = []
    lib.sgl_error.restype = c.c_char_p
    return lib


def _cuda():
    # Wheel distributions keep these out of the standard dlopen search path.
    import torch

    torch.cuda.init()
    if torch.cuda.current_device() != 0:
        raise RuntimeError("Expected the grant on visible device zero")
    major = torch.version.cuda.split(".")[0]
    for name, package in (("cublas", "cublas"), ("nvrtc", "cuda_nvrtc")):
        soname = f"lib{name}.so.{major}"
        candidates = [Path(root) / "nvidia" / pkg / "lib" / soname
                      for root in site.getsitepackages() for pkg in (package, f"cu{major}")]
        c.CDLL(str(next((p for p in candidates if p.is_file()), soname)))
    torch.cuda.synchronize()


def _preload(directory):
    # The grant provider can virtualize allocations at startup. Keep every
    # immutable tensor alive while the executor borrows its device address.
    import torch
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_bytes())["weight_map"]
    fp32 = (".A_log", ".D", ".dt_bias", ".gate.weight", ".gate.e_score_correction_bias")
    tensors = {}
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise RuntimeError("Unexpected checkpoint shard")
        with safe_open(directory / shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in tensors or index.get(key) != shard:
                    raise RuntimeError("Checkpoint index mismatch")
                dtype = torch.float32 if key.endswith(fp32) else torch.bfloat16
                tensors[key] = f.get_tensor(key).to(device="cuda", dtype=dtype).contiguous()
    if tensors.keys() != index.keys():
        raise RuntimeError("Incomplete checkpoint")
    return tensors


def _manifest(tensors):
    import torch

    result = {}
    for key, tensor in tensors.items():
        if (not tensor.is_contiguous() or tensor.device != torch.device("cuda:0")
                or tensor.dtype not in (torch.bfloat16, torch.float32)):
            raise RuntimeError("Invalid checkpoint allocation")
        result[key] = [tensor.data_ptr(), "bf16" if tensor.dtype == torch.bfloat16 else "f32",
                       list(tensor.shape)]
    return result


def _checked(lib, value):
    if value < 0:
        raise RuntimeError(lib.sgl_error().decode(errors="replace"))
    return value


class Engine:
    def __init__(self, hybrid, library=LIBRARY):
        from huggingface_hub import constants, snapshot_download
        from transformers import AutoTokenizer

        self.hybrid = hybrid
        self.library = library
        self.model_name, self.revision = NEMOTRON if hybrid else QWEN
        self.kv_bytes = None if hybrid else PAGES * WIDTH * 56 * 2048
        self.directory = Path(snapshot_download(
            self.model_name, revision=self.revision, local_files_only=constants.HF_HUB_OFFLINE,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "tokenizer.model"],
        ))
        self.tokenizer = AutoTokenizer.from_pretrained(self.directory, trust_remote_code=False)
        eos = json.loads((self.directory / "generation_config.json").read_bytes())["eos_token_id"]
        self.eos = set(eos if isinstance(eos, list) else [eos])
        if hybrid:
            if (self.tokenizer.encode("</think>", add_special_tokens=False) != [CLOSE_THINK]
                    or self.tokenizer.decode([CLOSE_THINK], skip_special_tokens=True) != "</think>"):
                raise RuntimeError("Unexpected Nemotron thinking delimiter")
            self.weights = _preload(self.directory)

    def steps(self, filename, row):
        if self.hybrid != (filename is None):
            raise RuntimeError("Incompatible state backing")
        _cuda()
        lib = _library(self.library)
        if self.hybrid:
            config = dict(model="nemotron", weights=_manifest(self.weights))
        else:
            config = dict(model="qwen", path=str(self.directory), file=filename)
        payload = json.dumps(config, separators=(",", ":")).encode()

        def session(plan):
            _checked(lib, lib.sgl_open(payload))
            try:
                while plan is not None:
                    token = _checked(lib, lib.sgl_step(json.dumps(plan).encode()))
                    plan = yield token
            finally:
                _checked(lib, lib.sgl_close(int(plan is None)))

        if self.hybrid:
            yield from webtool.cold_batches(session, row)
        else:
            yield from session(row)
