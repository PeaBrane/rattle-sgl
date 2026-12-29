"""CPU test of real Qwen preparation, launch, attention planning and replay. No numerical kernels."""

from contextlib import nullcontext
import ctypes
import importlib.util
from math import prod
import os
import sys
import threading
from types import ModuleType, SimpleNamespace

driver = ctypes.CDLL(os.environ["DRIVER"])
driver.issue.restype = None
pipeline = True
allocations = 0


def module(name, **items):
    m = sys.modules[name] = ModuleType(name)
    vars(m).update(items)
    return m


class Tensor:
    def __init__(self, data, device="cpu", pin=False, shape=None):
        self.values = list(data)
        self.device, self.pin = device, pin
        self.shape = shape or (len(self.values),)
        self.ticket = 0
        self.submitter = threading.get_ident()

    def numel(self):
        return len(self.values)

    def __getitem__(self, key):
        if isinstance(key, int):
            n = self.shape[1]
            key = slice(key * n, key * n + n)
        return Tensor(self.values[key], self.device, self.pin)

    def split(self, sizes):
        assert sum(sizes) == self.numel()
        chunks = []
        j = 0
        for n in sizes:
            chunks.append(self[j:j + n])
            j += n
        return chunks

    def view(self, rows, last):
        assert last == -1 and self.numel() % rows == 0
        self.shape = (rows, self.numel() // rows)
        return self

    def copy_(self, other, non_blocking=False):
        assert self.numel() == other.numel()
        if self.device == "cuda" and other.device == "cpu":
            assert non_blocking and (other.pin or not pipeline)
        if self.device == "cpu" and other.device == "cuda":
            assert non_blocking and self.pin
        self.values[:] = other.values
        return self

    def cuda(self, non_blocking):
        assert non_blocking and (self.pin or not pipeline)
        return Tensor(self.values, "cuda", shape=self.shape)

    def add_(self, delta):
        self.values[:] = [v + delta for v in self.values]

    def tolist(self):
        assert self.device == "cpu" and self.pin
        if self.ticket:
            assert driver.done(self.ticket)
            assert pipeline == (threading.get_ident() != self.submitter)
        return self.values


def empty(shape, dtype, device="cpu", pin_memory=False):
    global allocations
    allocations += 1
    if isinstance(shape, int):
        shape = (shape,)
    return Tensor([0] * prod(shape), device, pin_memory, shape)


def index_select(data, dim, indices, out):
    assert dim == 0
    assert all(t.pin and t.device == "cpu" for t in [data, indices, out])
    assert indices.numel() == out.numel()
    out.values[:] = [data.values[k] for k in indices.values]


class Attention:
    def __init__(self, workspace, backend, **kwargs):
        assert workspace == "shared" and backend == "fa2"
        self.graph = kwargs.get("use_cuda_graph", False)

    def plan(self, qo, kv, indices, last, h, g, d, width, **kwargs):
        lengths = kwargs.get("seq_lens")
        if not pipeline:
            assert lengths is None
            return
        assert all(t.pin and t.device == "cpu" for t in [qo, kv, last, lengths])
        if self.graph:
            assert indices.device == "cuda", "blocking CPU graph index copy"
        else:
            assert indices.device == "cpu" and indices.pin
        expected = [(b - a - 1) * width + n for a, b, n in zip(kv.values, kv.values[1:], last.values)]
        assert lengths.values == expected, (lengths.values, expected)


class Graph:
    replays = 0

    def capture_begin(self):
        self.capturing = True

    def capture_end(self):
        assert self.capturing
        self.capturing = False

    def replay(self):
        assert not self.capturing
        Graph.replays += 1


class Logits:
    def __init__(self, inputs, tails):
        self.inputs, self.tails = inputs, tails

    def argmax(self, dim):
        assert dim == -1
        values = self.inputs[0].values
        if self.tails is not None:
            values = [values[i] for i in self.tails.values]
        return Tensor(values, "cuda")


module("torch", Tensor=Tensor, inference_mode=lambda: lambda f: f, bfloat16=0, int32=1, int64=2,
       empty=empty, index_select=index_select, frombuffer=lambda b, dtype: Tensor(memoryview(b).cast("I")),
       cuda=SimpleNamespace(device=nullcontext, stream=nullcontext, CUDAGraph=Graph))
module("torch.nn")
module("torch.nn.functional")
module("flashinfer")
module("flashinfer.activation", silu_and_mul=None)
module("flashinfer.norm", fused_add_rmsnorm=None, rmsnorm=None)
module("flashinfer.prefill", BatchPrefillWithPagedKVCacheWrapper=Attention)
module("flashinfer.rope", apply_rope_pos_ids_inplace=None)
module("safetensors")
module("safetensors.torch", load_file=None)
spec = importlib.util.spec_from_file_location("source_qwen", os.environ["SOURCE_QWEN"])
real = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(real)


class Model(real.Qwen):
    def __init__(self, scenario, pages, width):
        self.workspace = "shared"
        self.stream = SimpleNamespace(device="cuda")
        self.prefill = Attention(self.workspace, backend="fa2")
        self.decode = {}
        self.num_pages, self.page_size, self.max_context = pages, width, 128
        self.scenario = scenario
        self.ticket = 0
        self.held = {}

    def _run(self, attention, inputs, tails=None):
        return Logits(inputs, tails)

    def prepare_pipeline(self, max_rows):
        assert pipeline and max_rows == 2
        abi = super().prepare_pipeline(max_rows)
        a, b = self._pipeline
        for key in vars(a):
            assert getattr(a, key) is not getattr(b, key)
        return "wrong-version" if self.scenario == "mismatch" else abi

    def launch(self, packed, sizes, *args):
        assert self.scenario != "mismatch", "version mismatch allowed warmup"
        assert bool(args) == pipeline
        if not pipeline:
            assert not hasattr(self, "_pipeline")
        before, replays = allocations, Graph.replays
        if pipeline:
            bank, bucket = args
            assert bank not in self.held or driver.done(self.held[bank])
            if bucket is not None and self.scenario == "cold":
                self._pipeline[bank].decode.clear()
        out = super().launch(packed, sizes, *args)
        if pipeline and bucket is None:
            return out  # synchronous graph warmup
        self.ticket += 1
        if pipeline:
            assert Graph.replays - replays == int(bucket > 0)
            assert allocations == before, "unexpected allocation on hot path"
            self.held[bank] = self.ticket
        out.ticket = self.ticket
        driver.issue(self.ticket, pipeline)
        return out


def open_device(path, device, pages, width):
    global pipeline
    pipeline = path != "sync"
    return Model(path, pages, width), 77, 128, 151936, [(555, pages * width * 8)]
