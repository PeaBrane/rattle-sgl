"""Check EP2 transport, native expert parity and cancellation at Rattle grants."""

import subprocess
import sys
from contextlib import closing
from dataclasses import asdict, astuple, replace
from pathlib import Path

import torch

from protocols.ranks.adapter import Plan
from tests.ep_check import CASES, check
from tests.fixtures.driver import Driver
from tests.moe_lab import (
    BF, SEED, cases, check_routes, error, native, noise, reference, require, save, tag,
)

ZERO = (0, 0, 0, 0)


def ports(matrix, rank, ordinal):
    row = matrix[rank * 2:rank * 2 + 2]
    column = matrix[rank::2]
    return row + column if ordinal == 0 else column + row


class ExpertLeader:
    """One caller on rank zero. Any unexpected reply permanently fences the caller."""

    def __init__(self, binary, epoch):
        self.proc = subprocess.Popen(
            [Path(binary).resolve()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="ascii", bufsize=1,
        )
        self.proc.stdin.write(f"ep {epoch}\n")
        self.state = (epoch, 0, 0, 0, 0, 4, 4, 0, 2, *ZERO)
        self.history = []
        self.fenced = False

    def close(self):
        with self.proc:
            self.proc.stdin.close()
            if self.proc.wait():
                raise ChildProcessError(f"EP gate exited {self.proc.returncode}")

    def command(self, plan, op, rank=0, ordinal=0, counts=ZERO, *, quiet=False, reject=False):
        if self.fenced:
            raise RuntimeError("EP gate fenced")
        self.fenced = True
        message = (op, rank, *astuple(plan), ordinal, *counts, int(quiet))
        if len(message) != 12 or any(type(v) is not int or not 0 <= v < 2**64 for v in message):
            raise RuntimeError("invalid EP command")
        self.proc.stdin.write(" ".join(map(str, message)) + "\n")
        reply = tuple(map(int, self.proc.stdout.readline().split()))
        if len(reply) != 14 or reply[0] != int(not reject):
            raise RuntimeError(f"unexpected EP reply {message} -> {reply}")
        state = reply[1:]
        if reject:
            if state != self.state:
                raise RuntimeError("rejection changed EP state")
        else:
            expected = counts if op == 0 else self.state[9:]
            if state == self.state or state[:4] != astuple(plan) or state[9:] != expected:
                raise RuntimeError("EP identity or layout changed")
        self.state = state
        self.history.append((message, reply))
        self.fenced = False
        return state


def fixture(cfg):
    # Six candidates plus a lower raw score for expert 2. Correction must
    # replace the last one. Tokens 0 and 1 exercise a nontrivial inverse.
    choices = [[64, 65, 66, 67, 68, 3], [80, 3, 81, 82, 83, 84], [3, 4, 5, 6, 7, 8]]
    for token in range(3, 256):
        candidates = [(token * 11 + 29 * i) % cfg.experts for i in range(7)]
        choices.append([v for v in candidates if v != 2][:6])
    table = noise(2001, 256, cfg.width)
    table[:, :cfg.experts] = -2
    table[:, 2] = 0
    scores = 3 - torch.arange(6, device="cuda", dtype=BF) / 4
    table[torch.arange(256, device="cuda")[:, None], torch.tensor(choices, device="cuda")] = scores
    return table


def stage(driver, gate, probe, rows, plan, matrix, pins, index, stop):
    def cancel():
        gate.command(plan, 4)
        for row in rows:
            require(driver.cancel(row.rid), "scheduler refused cancellation")
        require(driver.stats()["pinned"] == pins, "cancel released a page")

    splits = [ports(matrix, rank, index) for rank in range(2)]
    for rank, spec in enumerate(splits):
        gate.command(plan, 2, rank, index, (spec[0] + 1, *spec[1:]), reject=True)
        gate.command(plan, 2, rank, index, spec)
    receipt = probe.stage(index, cancel if stop == index else None)
    for rank, spec in enumerate(splits):
        require(receipt["peer"][rank] == spec[1-rank] * 5376, "wrong NCCL peer payload")
        if not index:
            require(receipt["assignments"][rank] == sum(spec[2:]), "wrong expert count")
        gate.command(plan, 3, rank, index, spec, reject=True)
        gate.command(replace(plan, seq=plan.seq - 1), 3, rank, index, spec, quiet=True, reject=True)
        gate.command(plan, 5, reject=True)
        require(driver.stats()["pinned"] == pins, "early retirement")
        state = gate.command(plan, 3, rank, index, spec, quiet=True)
    require(state[4:7] == (index + 1, 1, 1), "joint completion failed")
    if index == 0 and stop == "between":
        cancel()
    if index == 0 and stop in (0, "between"):
        gate.command(plan, 2, 0, 1, ports(matrix, 0, 1), reject=True)
        probe.send({"cancel": 1})
    return receipt


def exercise(driver, gate, probe, reports):
    cfg = cases()["nemotron"]
    table = fixture(cfg)
    prefix = list(range(3, 131))
    prompts = {r: prefix + list(range(132 + 19 * r, 151 + 19 * r)) for r in (1, 2, 3)}
    last = {}
    for seq, (name, rids, start, length, stop) in enumerate(CASES, 1):
        small = start == 0 and length == 1
        if not start or name == "fork":
            for rid in rids:
                prompt = ([2] if name == "idle" else [rid - 1]) if small else prompts[rid]
                require(driver.submit(rid, prompt, 1 if small else 2), "admission failed")
        rows = driver.plan()
        require([r.rid for r in rows] == list(rids), "scheduler batch mismatch")
        for row in rows:
            if small:
                expected = [2] if name == "idle" else [row.rid - 1]
            elif start == 147:
                expected = [last[row.rid]]
            else:
                expected = prompts[row.rid][start:start + length]
            require(row.start == start and row.tokens == expected, "wrong scheduler input")
        x = table[[v for row in rows for v in row.tokens]]
        probe.send(dict(case="nemotron", mode="ep", sizes=[length] * len(rows)), x)
        observed = probe.receive()
        ids, weights, weight_error = check_routes(cfg, x, observed)
        require((ids[:, 0] == 2).all().item(), "bias-driven replacement missing")
        sources = [i for i, row in enumerate(rows) for _ in row.tokens]
        matrix = [0] * 4
        for source, choices in zip(sources, ids.tolist(), strict=True):
            for expert in choices:
                matrix[2 * source + expert // 64] += 1
        require(matrix == observed["matrix"], "incorrect EP plan")
        descriptor = dict(name=name, cfg=asdict(cfg), seed=SEED, rows=[asdict(r) for r in rows],
                          sources=sources, dtype=str(x.dtype), operations=["dispatch", "combine"],
                          **observed)
        plan = Plan(19, seq, tag(descriptor), 2)
        pins = driver.stats()["pinned"]
        require(pins > 0, "scheduler pages not held")
        gate.history.clear()
        gate.command(plan, 0, counts=tuple(matrix))
        for rank in range(2):
            gate.command(plan, 1, rank, counts=tuple(matrix))
        receipts = [stage(driver, gate, probe, rows, plan, matrix, pins, 0, stop)]
        references = [None, None]
        tokens = [0] * len(rows)
        if stop not in (0, "between"):
            receipts.append(stage(driver, gate, probe, rows, plan, matrix, pins, 1, stop))
            output = probe.tensor(*x.shape)
            slots = probe.tensor(len(x), cfg.topk, cfg.width)
            target, expected_slots = reference(cfg, x, ids, weights)
            for rank in range(len(rows)):
                span = slice(rank * length, (rank + 1) * length)
                references[rank] = dict(assignment=error(slots[span], expected_slots[span]),
                                        output=error(output[span], target[span]))
            tokens = receipts[1]["tokens"]
            require(tokens == output.view(len(rows), length, -1)[:, -1, :256].argmax(-1).tolist(),
                    "incorrect native fixture tokens")
        require(driver.stats()["pinned"] == pins, "lost pins before decision")
        decision = gate.command(plan, 5)[8]
        gate.command(plan, 5, reject=True)
        require(decision == (1 if stop is None else 2), "incorrect EP decision")
        events = driver.complete(rows, tokens)
        for row, event in zip(rows, events, strict=True):
            require(row.rid == event.rid and event.reason != "stale", "wrong scheduler event")
            if stop is not None:
                require(event.reason == "cancelled" and event.token is None, "published after cancellation")
            if event.token is not None:
                last[event.rid] = event.token
        for rank in range(2):
            gate.command(plan, 6, rank)
        stats = driver.stats()
        for rank, report in enumerate(reports):
            stages = []
            for i, receipt in enumerate(receipts):
                split = ports(matrix, rank, i)
                stages.append(dict(ordinal=i, split=split, send_bytes=5376 * sum(split[:2]),
                                   recv_bytes=5376 * sum(split[2:]), enqueued=True, synchronized=True,
                                   peer_bytes=receipt["peer"][rank],
                                   expert_rows=receipt.get("assignments", [0, 0])[rank]))
            report["plans"].append(dict(plan=asdict(plan), pins=pins, descriptor=descriptor,
                                        decision="commit" if decision == 1 else "abort",
                                        stages=stages, reference=references[rank], scheduler=stats,
                                        weight_error=weight_error, history=list(gate.history),
                                        events=[asdict(e) for e in events]))


@torch.no_grad()
def main(binary, controller, executor):
    reports = [dict(plans=[]) for _ in range(2)]
    with (closing(Driver(binary, 64, 16, 2, 128)) as driver, closing(ExpertLeader(controller, 19)) as gate,
          native(executor) as probe):
        exercise(driver, gate, probe, reports)
    save("ep", reports)
    check(Path("results"))


if __name__ == "__main__":
    main(*sys.argv[1:])
