"""Check the native TP2 hybrid slice over HTTP against cold CPU reference math."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
import json
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import Event

from tests import reactor
from tests.native_device import device_ports
from tests.tp_reactor import DONE, PACKET, READY


TIMEOUT = 180
PREFIX = list(range(1000, 1128))
PROMPTS = {4: PREFIX + [400], 5: PREFIX + [400],
           7: PREFIX + list(range(600, 619)), 8: PREFIX + list(range(800, 819))}
# Request IDs, start, token count, completed collective ordinals, commit.
PLANS = [([1], 0, 128, 0, False), ([2], 0, 128, 2, False), ([3], 0, 128, 6, False),
         ([4], 0, 128, 6, True), ([4], 128, 1, 6, True), ([4], 129, 1, 6, True),
         ([5], 128, 1, 6, True), ([5], 129, 1, 6, True), ([6], 0, 128, 0, False),
         ([7, 8], 128, 19, 6, True), ([7, 8], 147, 1, 6, True)]


def relay(source, target):
    while data := source.recv(65536):
        target.sendall(data)
    with suppress(OSError):
        target.shutdown(socket.SHUT_WR)


class FollowerReceipts:
    """Pause one real follower receipt to make HTTP cancellation deterministic."""

    def __init__(self):
        self.pause = None

    @contextmanager
    def hold(self, opcode, ordinal):
        reached, resume = Event(), Event()
        assert self.pause is None
        self.pause = opcode, ordinal, reached, resume
        try:
            yield reached
        finally:
            self.pause = None
            resume.set()

    def relay(self, source, target):
        with source.makefile("rb") as reader:
            hello = reader.read(20)
            assert len(hello) == 20 and hello.startswith(b"RDY3"), hello
            target.sendall(hello)
            while frame := reader.read(PACKET.size):
                _, rid, ordinal, opcode, _ = PACKET.unpack(frame)
                pause = self.pause
                if rid == 0 and pause is not None and pause[:2] == (opcode, ordinal):
                    _, _, reached, resume = pause
                    reached.set()
                    assert resume.wait(TIMEOUT), "held follower receipt was not released"
                target.sendall(frame)
        with suppress(OSError):
            target.shutdown(socket.SHUT_WR)


def stop_socket(link):
    with suppress(OSError):
        link.shutdown(socket.SHUT_RDWR)


def read_tokens(stream, rid):
    tokens = []
    for _ in range(2):
        event = reactor.read_event(stream)
        assert event["id"] == rid, event
        tokens.append(event["token"])
    reactor.finish(stream, rid, "length")
    return tokens


def exercise(port, receipts):
    for rid, point in enumerate(((READY, 6), (DONE, 1), (DONE, 5)), 1):
        with receipts.hold(*point) as reached, reactor.generate(port, rid, [rid] * 128, 2) as stream:
            assert reached.wait(TIMEOUT), (rid, point)
            reactor.cancel(port, rid, stream)
            reactor.wait_metrics(port, active=1, pinned=8, inflight=1, terminals=rid, cancelled=rid)
            assert reactor.request_json(port, "GET", "/cache") == [], "aborted pages published"
        reactor.wait_metrics(port, **reactor.IDLE, terminals=rid, hits=0)

    tokens = {}
    for rid, hits in ((4, 0), (5, 128)):
        with reactor.generate(port, rid, PROMPTS[rid], 2) as stream:
            tokens[rid] = read_tokens(stream, rid)
        reactor.wait_metrics(port, **reactor.IDLE, terminals=rid, hits=hits)
    assert tokens[4] == tokens[5], (tokens[4], tokens[5])

    # Admit both forks while an unrelated request owns the only in-flight plan.
    with ExitStack() as stack:
        with receipts.hold(READY, 6) as reached, reactor.generate(port, 6, [2300] * 128, 2) as blocker:
            assert reached.wait(TIMEOUT), "fork batch blocker did not reach READY"
            forks = {rid: stack.enter_context(reactor.generate(port, rid, PROMPTS[rid], 2)) for rid in (7, 8)}
            reactor.wait_metrics(port, active=1, waiting=2, inflight=1)
            reactor.cancel(port, 6, blocker)
        for rid, stream in forks.items():
            tokens[rid] = read_tokens(stream, rid)
    final = reactor.wait_metrics(port, **reactor.IDLE, terminals=8, cancelled=4, hits=384, stale=0)
    return tokens, final


def run_native(binary, executor, directory, logfile):
    with logfile.open("wb") as error, subprocess.Popen(
        [executor, "--mode", "tp", "--port", "0", "--rank-port", "0", "--model", "hybrid-slice"],
        env={**os.environ, "RATTLE_TP_RECEIPTS": str(directory)},
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=error, bufsize=0,
    ) as worker:
        try:
            ports = device_ports(worker, 2)
            with ThreadPoolExecutor(max_workers=4) as pool, ExitStack() as stack:
                listeners = [reactor.listener(stack, TIMEOUT) for _ in ports]
                host = reactor.start_process(stack, binary, "--serve-tp2", "0",
                                             *(str(s.getsockname()[1]) for s in listeners), "--kv-events")
                receipts = FollowerReceipts()
                tasks = []
                for rank, (listener, target) in enumerate(zip(listeners, ports, strict=True)):
                    link = stack.enter_context(listener.accept()[0])
                    device = stack.enter_context(socket.create_connection((reactor.HOST, target), TIMEOUT))
                    stack.callback(stop_socket, link)
                    stack.callback(stop_socket, device)
                    tasks.append(pool.submit(relay, link, device))
                    tasks.append(pool.submit(receipts.relay if rank == 1 else relay, device, link))
                port = reactor.listen_port(host.stdout)
                result = exercise(port, receipts)
                assert reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}
                assert host.wait(timeout=TIMEOUT) == 0, "Rattle host failed"
                for task in tasks:
                    task.result(timeout=TIMEOUT)
                assert worker.wait(timeout=TIMEOUT) == 0, f"native TP2 executor failed, see {logfile}"
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait(timeout=TIMEOUT)
    return result


def read_plans(logfile):
    plans = []
    for line in logfile.read_text().splitlines():
        if line.startswith("tp2 receipts "):
            plans.append(json.loads(line.removeprefix("tp2 receipts ")))
    return plans


def check(directory, plans, sampled):
    import torch

    from tests import tp_oracle as oracle

    torch.set_num_threads(min(os.cpu_count() or 1, 4))
    reads = {rid: [] for rid in sampled}
    ticket = 0
    for plan, (rids, start, count, launched, commit) in zip(plans, PLANS, strict=True):
        tickets = list(range(ticket + 1, ticket + len(rids) + 1))
        ticket = tickets[-1]
        assert plan["tickets"] == tickets and plan["rids"] == rids, plan
        assert plan["launched"] == launched, plan
        assert plan["starts"] == [start] * len(rids) and plan["counts"] == [count] * len(rids), plan
        assert plan["commit"] == commit, plan
        dumps = [directory / f"{tickets[0]}-{rank}.bf16" for rank in (0, 1)]
        if not commit:
            assert not plan["tokens"] and not any(path.exists() for path in dumps), plan
            continue
        assert plan["reused"] == [start > 0] * len(rids), plan
        raw = dumps[0].read_bytes()
        assert raw == dumps[1].read_bytes(), f"ranks disagree on logits for tickets {tickets}"
        observed = oracle.read_logits(raw, len(rids))
        for rid, row, prediction in zip(rids, observed, plan["tokens"], strict=True):
            position = start + count - 1
            if position >= len(PROMPTS[rid]) - 1:
                assert prediction == sampled[rid][position + 1 - len(PROMPTS[rid])], plan
            reads[rid].append((position, row, prediction))

    # Same-prompt warm and cold runs share an independent recomputation.
    cases = {}
    for rid, observations in reads.items():
        history = tuple(PROMPTS[rid] + sampled[rid][:-1])
        cases.setdefault(history, []).extend((rid, *observation) for observation in observations)
    errors = []
    for history, observations in cases.items():
        positions = sorted({position for _, position, _, _ in observations})
        reference = dict(zip(positions, oracle.logits(history, positions), strict=True))
        for rid, position, observed, prediction in observations:
            errors.append({"rid": rid, "position": position,
                           **oracle.check_logits(observed, reference[position], prediction)})
    return errors


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--executor", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logfile = args.output / "tp-worker.log"
    reactor.TIMEOUT = TIMEOUT
    with TemporaryDirectory() as directory:
        sampled, scheduler = run_native(args.binary.resolve(), args.executor.resolve(), directory, logfile)
        plans = read_plans(logfile)
        errors = check(Path(directory), plans, sampled)
    report = {"passed": True, "slice": "M*EME", "synthetic": True,
              "plans": plans, "scheduler": scheduler, "errors": errors}
    (args.output / "tp-parity.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
