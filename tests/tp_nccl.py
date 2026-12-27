"""Run the native TP2 host against the seeded Nemotron-H slice on two CUDA ranks."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.profiler import ProfilerActivity, profile

from serving.ranks import Collective, descriptor
from tests import ranks, reactor
from tests.hybrid_lab import Batch, SEED, SLICE, Slice
from tests.tp_reactor import (
    ABORT, COMMIT, DONE, FINISH, Lane, PAGES, PERMIT, READY, RELEASE, WIDTH,
    listener, start,
)


class Aborted(Exception):
    pass


def both(control, value):
    gathered = [None, None]
    dist.all_gather_object(gathered, value, group=control)
    return gathered


class Compute:
    """A permit covers the local work leading to one matching NCCL call."""

    def __init__(self, lane, control, port, script, cancel_after):
        self.lane, self.control, self.port = lane, control, port
        self.script, self.cancel_after = script, cancel_after
        self.completed = []
        self.commands = []
        self.done = []
        self.stopped = False

    def agree(self, *value):
        a, b = both(self.control, (self.lane.seq, value))
        ranks.require(a == b, f"rank disagreement at {value[0]}")

    def cancel(self):
        if self.lane.rank == 0:
            reply = reactor.request_json(self.port, "DELETE", f"/generate/{self.rid}")
            ranks.require(reply == {"cancelled": True}, "Stop did not cancel the live row")
            self.check_pins()
        # Neither rank can send READY or DONE until the host observes Stop.
        self.agree("cancel", self.rid, self.cancel_after)
        self.stopped = True

    def check_pins(self):
        reactor.wait_metrics(self.port, active=1, inflight=1, pinned=8, committed=9,
                             terminals=self.rid, cancelled=self.rid, hits=0)
        ranks.require(reactor.request_json(self.port, "GET", "/cache") == [],
                      "published a cancelled prefix before release")

    def boundary(self, index):
        received = self.lane.command()
        self.agree("command", received)
        self.commands.append(received)
        if received == (FINISH, ABORT):
            raise Aborted
        expected = (FINISH, COMMIT) if index == len(self.script) else (PERMIT, index)
        ranks.require(not self.stopped and received == expected,
                      f"unexpected command {received} at boundary {index}")

    def complete(self, index):
        torch.cuda.synchronize()
        self.lane.event(DONE, index)
        self.done.append(index)
        self.boundary(index + 1)

    def exchange(self, op, layer, tensor, output=None):
        i = len(self.completed)
        operand = Collective(op, layer, tuple(tensor.shape), str(tensor.dtype))
        valid = (i < len(self.script) and operand == self.script[i]
                 and tensor.is_cuda and tensor.device.index == self.lane.rank and tensor.is_contiguous())
        if op == "gather":
            valid = (valid and output is not None and output.is_contiguous()
                     and output.dtype == tensor.dtype and output.device == tensor.device
                     and output.shape == (2 * tensor.size(0), *tensor.shape[1:]))
        self.agree("operand", i, operand, valid)
        ranks.require(valid, f"bad operand {i}")
        if op == "sum":
            work = dist.all_reduce(tensor, async_op=True)
        else:
            work = dist.all_gather_into_tensor(output, tensor, async_op=True)
        self.agree("issued", i)
        if i == self.cancel_after:
            self.cancel()
        work.wait()
        self.completed.append([op, layer, tensor.numel() * tensor.element_size()])
        if i + 1 == len(self.script) and not self.stopped:
            # Only a live final ordinal still needs logits and sampling before DONE.
            return
        self.complete(i)

    def reduce(self, layer, tensor):
        self.exchange("sum", layer, tensor)

    def gather(self, layer, output, tensor):
        self.exchange("gather", layer, tensor, output)

    def run(self, engine, rows, histories):
        row, = rows
        self.rid = row.rid
        script = descriptor(rows, self.script)
        self.agree("proposal", script, self.cancel_after)
        record = dict(seq=self.lane.seq, rows=[asdict(r) for r in rows], script=self.script,
                      commands=self.commands, collectives=self.completed,
                      done=self.done, cancel_after=self.cancel_after)
        recurrent = [layer for layer in engine.layers if isinstance(layer, engine.k.Mamba)]
        if self.cancel_after != -1:
            ranks.require(row.start == 0 and all(not layer.saved for layer in recurrent),
                          "cancellation fixture needs a cold prefix")
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            if self.cancel_after is None:
                self.cancel()
            self.lane.event(READY, len(self.script))
            try:
                self.boundary(0)
                batch = Batch(rows, histories, WIDTH, PAGES)
                actual = ranks.forward(engine, batch, self)
                ranks.require(len(self.completed) == len(self.script), "incomplete script")
                record["errors"] = engine.check(actual, batch)
                tokens = record["errors"]["logits"]["tokens"]
                self.agree("sample", tokens)
                self.complete(len(self.script) - 1)
                decision = COMMIT
                for row, token in zip(rows, tokens, strict=True):
                    self.lane.reply(row, token)
            except Aborted:
                decision = ABORT
                for layer in recurrent:
                    layer.saved.clear()
                if self.lane.rank == 0 and self.stopped:
                    self.check_pins()
            ranks.require(descriptor(rows, self.script) == script, "mutated descriptor")
            torch.cuda.synchronize()
            self.agree("release", decision, self.completed, self.done)
            self.lane.event(RELEASE, decision)
            record["release"] = decision
        ranks.require(decision == (COMMIT if self.cancel_after == -1 else ABORT),
                      "wrong TP decision")
        ranks.require(self.done == list(range(len(self.completed))), "missing synchronized ordinal")
        record.update(decision=decision, launches=ranks.launches(prof))
        ranks.check_trace(record, (self.cancel_after, [row.rid], row.start, len(row.tokens)))
        return record


def exercise(engine, lane, control, port, report):
    prefix = list(range(1000, 1128))
    ticket = 0
    # None stops before permit zero. Integers name an enqueued ordinal, -1 never stops.
    cases = [
        (None, list(range(100, 228)), [(0, 128)]),
        (1, list(range(500, 628)), [(0, 128)]),
        (len(ranks.LAYERS), list(range(700, 828)), [(0, 128)]),
        (-1, prefix + list(range(400, 419)), [(0, 128), (128, 19), (147, 1)]),
        (-1, prefix + list(range(600, 619)), [(128, 19), (147, 1)]),
    ]
    for rid, (point, prompt, spans) in enumerate(cases, 1):
        with ExitStack() as stack:
            if lane.rank == 0:
                stream = stack.enter_context(reactor.generate(port, rid, prompt, 2))
            histories = {rid: prompt[:spans[0][0]]}
            last = None
            for start_at, length in spans:
                rows = lane.prepare()
                row, = rows
                ticket += 1
                expected = prompt[start_at:start_at + length] if start_at < len(prompt) else [last]
                ranks.require((row.rid, row.ticket, row.start, row.tokens) ==
                              (rid, ticket, start_at, expected), "wrong scheduler row")
                worker = Compute(lane, control, port, tuple(ranks.schedule(rows)), point)
                record = worker.run(engine, rows, histories)
                report["plans"].append(record)
                if point == -1 and start_at + length >= len(prompt):
                    last, = record["errors"]["logits"]["tokens"]
                    if lane.rank == 0:
                        ranks.require(reactor.read_event(stream) == {"id": rid, "token": last},
                                      "wrong output token")
            if lane.rank == 0:
                reactor.finish(stream, rid, "length" if point == -1 else "cancelled")
                stats = reactor.wait_metrics(port, **reactor.IDLE, cancelled=min(rid, 3),
                                             terminals=rid, hits=spans[0][0], stale=0)
                stats["cache_edges"] = len(reactor.request_json(port, "GET", "/cache"))
                ranks.require(stats["cache_edges"] == (0, 0, 0, 9, 10)[rid - 1],
                              "wrong cache publication after release")
                report["scheduler"].append(stats)


def run(binary, output):
    rank = int(os.environ["LOCAL_RANK"])
    ranks.require(torch.cuda.device_count() == 2 and int(os.environ["WORLD_SIZE"]) == 2,
                  "requires two local CUDA ranks")
    torch.cuda.set_device(rank)
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
    from tests import hybrid_kernels as k

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", tp_size=2))
    ranks.require(k.PAGE == WIDTH and SLICE == ranks.LAYERS, "fixture mismatch")
    k.PAGES = PAGES
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    timeout = timedelta(minutes=5)
    dist.init_process_group("nccl", timeout=timeout)
    control = dist.new_group(backend="gloo", timeout=timeout)
    ranks.require(dist.get_rank() == rank and dist.get_backend() == "nccl", "wrong rank or backend")
    report = dict(rank=rank, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(), synthetic=True,
                  seed=SEED, slice=SLICE, passed=False, plans=[], scheduler=[])
    reactor.TIMEOUT = 180
    try:
        with ExitStack() as stack, torch.no_grad():
            engine = Slice(k, rank)
            dist.barrier(device_ids=[rank])
            torch.cuda.synchronize()
            sock = listener(stack, reactor.TIMEOUT)
            ports = both(control, sock.getsockname()[1])
            incarnation = both(control, os.urandom(16))[0]
            if rank == 0:
                proc = start(stack, binary, ports)
            lane = Lane(stack, sock, rank, incarnation, timeout=reactor.TIMEOUT)
            port = reactor.listen_port(proc.stdout) if rank == 0 else None
            exercise(engine, lane, control, port, report)
            if rank == 0:
                reactor.request_json(port, "POST", "/drain", status=202)
                ranks.require(proc.wait(timeout=reactor.TIMEOUT) == 0, "native host failed")
            ranks.require(lane.reader.read(1) == b"", "trailing rank traffic")
            dist.barrier(group=control)
            report["passed"] = True
    finally:
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        output.mkdir(exist_ok=True, parents=True)
        (output / f"native-tp-{rank}.json").write_text(json.dumps(report, indent=2))
        dist.destroy_process_group(control)
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.binary.resolve(), args.output)
