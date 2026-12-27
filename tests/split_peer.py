"""Peer HiCache and cross-process lazy P/D on one live Rattle scheduler."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import select
import socket
import sys
from threading import Event
from uuid import UUID

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serving import tier_device
from serving.compute_worker import CONFIG, COUNT, REPLY, ROW, _read_exact
from serving.pd_device import LANES
from tests import pd_replay, reactor
from tests.device_parity import ReplyGate
from tests.native_device import device_ports
from tests.reactor_worker import child
from tests.reuse_parity import DOMAIN, WIDTH, Trial, check, equal, idle, prompts


def capture(listener, port, lane, arm, gate, stop):
    """Relay one serial workload lane, retaining the usual PD replay row format."""
    while not select.select([listener], [], [], 0.1)[0]:
        if stop.is_set():
            return
    with ExitStack() as stack:
        host, reader = reactor.accept_lane(stack, listener, timeout=500)
        config = _read_exact(reader, tier_device.CONFIG.size)
        worker, replies, ready = pd_replay.connect(stack, port, config)
        # Only the replay decoder omits the final CPU capacity word.
        arm["configs"][lane] = config[:CONFIG.size].hex()
        host.sendall(ready)
        while prefix := reader.read(COUNT.size):
            assert COUNT.unpack(prefix) == (1,)
            header = _read_exact(reader, ROW.size)
            rid, ticket, start, pages, count = ROW.unpack(header)
            assert 0 < pages <= 256 and 0 < count <= pages * WIDTH - start
            frame = prefix + header + _read_exact(reader, (pages + count) * COUNT.size)
            worker.sendall(frame)
            reply = _read_exact(replies, REPLY.size)
            if lane >= 2:
                assert REPLY.unpack(reply) == (rid, ticket, 0, 0)
            arm["batches"].append((lane, frame.hex(), reply.hex()))
            if LANES[lane] == "pd":
                gate.forward(worker, reply)
            host.sendall(reply)


def device_ids(model):
    if model == "mock":
        return {}
    import torch

    if torch.cuda.device_count() < 2:
        raise RuntimeError("split probe requires two visible GPUs")
    # Resolve within the parent's visibility mask. Each executor runs on
    # ordinal zero of its own single-device mask.
    devices = [str(torch.cuda.get_device_properties(i).uuid) for i in range(2)]
    p, d = ("GPU-" + str(UUID(value.removeprefix("GPU-"))) for value in devices)
    assert p != d, "prefill and decode require distinct GPUs"
    return {"peer": p, "prefill": p, "decode": d}


def serve(stack, args, report, donor=None):
    def device(mode, lanes, *flags):
        gpu = report["devices"].get(mode, "")
        proc = stack.enter_context(child(
            "env", f"CUDA_VISIBLE_DEVICES={gpu}", args.worker, "--model", args.model,
            "--mode", mode, *flags,
        ))
        report["pids"][mode] = proc.pid
        return device_ports(proc, lanes)

    if donor is not None:
        decode, transfer = device("decode", 2)
    with socket.socket() as sock:
        sock.bind((reactor.HOST, 0))
        data = sock.getsockname()[1]
    listen = ("--peer-listen", f"{reactor.HOST}:{data}")
    arm = dict(requests=[], data=data)
    gate = ReplyGate()
    if donor is None:
        flag, epoch = "--serve-peer", "11"
        ports = device("peer", 5, *listen)
    else:
        flag, epoch = "--serve-split-peer", "12"
        ports = device("prefill", 7, *listen, "--decode-port", str(transfer),
                       "--peer", f"{donor.port}={reactor.HOST}:{donor.report['data']}")
        ports.append(decode)
        arm.update(configs=[None] * len(LANES), batches=[])
        stop = Event()
        listeners = [reactor.listener(stack) for _ in LANES]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(LANES)))
        # Replay order P, D, P→D, D→P differs from the host's startup order.
        for lane, index in enumerate((0, 7, 1, 2)):
            listener = listeners[lane]
            job = pool.submit(capture, listener, ports[index], lane, arm, gate, stop)
            ports[index] = listener.getsockname()[1]
            stack.callback(job.result)
        stack.callback(stop.set)
    host = stack.enter_context(child(
        args.host, flag, "0", *map(str, ports), "--route-epoch", epoch,
        "--peer-domain", str(DOMAIN), "--kv-events",
    ))
    return Trial(args, reactor.listen_port(host.stdout), gate, arm)


def cancel_copy(target, hint, prompt):
    port = target.port
    before = idle(port, True)
    rid = before["terminals"] + 1
    body = " ".join(map(str, (*hint, 8, *prompt))).encode("ascii")
    row = dict(case="cancel", rid=rid, prompt=prompt, tokens=[], finish="cancelled")
    target.report["requests"].append(row)
    with target.gate.pause(), reactor.request(port, "POST", f"/generate/{rid}", body=body) as stream:
        target.gate.wait()
        reactor.cancel(port, rid, stream)
        held = reactor.request_json(port, "GET", "/metrics")
        assert held["active"] == held["inflight"] == held["pinned"] == 1, held
        assert held["committed"] == (len(prompt) + 8 - 2) // WIDTH + 1, held
        assert held["pd_tokens"] == before["pd_tokens"], held
    after = idle(port, True)
    assert after["terminals"] == rid and after["cancelled"] == before["cancelled"] + 1
    assert after["peer_imports"] == before["peer_imports"] + 1
    with reactor.generate(port, rid, prompt, 8, status=409):
        pass
    return dict(pinned=held["pinned"], committed=held["committed"], retired=after["committed"] == 0)


def evidence(arm):
    pd_replay.summarize(arm)
    # Every covered position exactly once, including page pulls and the cancelled copy.
    spans = {
        "import": ((144, 157), (157, 168), (0, 157), (0, 0)),
        "append": ((0, 0), (160, 176), (0, 0), (0, 0)),
        "long": ((176, 209), (209, 216), (176, 209), (144, 176)),
        "cancel": ((0, 0), (0, 0), (0, 16), (0, 0)),
        "stale_retry": ((16, 152), (152, 159), (0, 152), (0, 0)),
        "cpu_retry": ((144, 152), (152, 159), (0, 152), (0, 0)),
    }
    slots = {case: {lane: [] for lane in LANES} for case in spans}
    tickets = []
    for batch in arm["receipts"]:
        row, = batch["rows"]
        tickets.append(row["ticket"])
        case = arm["requests"][row["rid"] - 1]["case"]
        slots[case][batch["lane"]].extend(range(row["start"], row["start"] + row["count"]))
    assert tickets == sorted(set(tickets))
    for case, ranges in spans.items():
        for lane, span in zip(LANES, ranges, strict=True):
            assert slots[case][lane] == list(range(*span)), (case, lane, slots[case][lane])
    return {case: {lane: len(ids) for lane, ids in rows.items()} for case, rows in slots.items()}


def run(args):
    seed, other = prompts(args.model)
    report = dict(checks={}, pids={}, model=Path(args.model).name, devices=device_ids(args.model))
    with ExitStack() as stack:
        donor = serve(stack, args, report)
        first = donor.request("seed", seed, 12)
        check(first, hits=0, restores=0, peer_imports=0)
        assert reactor.request_json(donor.port, "POST", "/drop_gpu") == {"dropped": True}
        repeat = donor.request("seed_cpu_repeat", seed, 12)
        check(repeat, hits=0, restores=9, peer_imports=0)
        equal(report, "donor_cold_vs_cpu_repeat", first, repeat)
        report["reference"] = dict(cold=first["tokens"], cpu_repeat=repeat["tokens"])
        short = seed + first["tokens"]
        second = donor.request("short", short)
        long = short + second["tokens"] + other[:32]
        third = donor.request("long", long)
        fallback = donor.request("other", other)
        target = serve(stack, args, report, donor)
        assert len(set(report["pids"].values())) == 3
        hint = ("peer", 12, donor.port, 11, 0)
        imported = target.request("import", seed, 12, hint=(*hint, 9))
        check(imported, peer_imports=9, restores=9, hits=0, pd_tokens=157, dp_pages=0)
        equal(report, "import", first, imported)
        append = target.request("append", short)
        check(append, hits=160, local_prefills=1, pd_tokens=0, dp_pages=0)
        equal(report, "append", second, append)
        pulled = target.request("long", long)
        check(pulled, hits=176, dp_pages=2, pd_tokens=33, spills=2)
        equal(report, "long", third, pulled)
        report["cancel"] = cancel_copy(target, (*hint, 1), other)
        retry = target.request("stale_retry", other, hint=("peer", 12, donor.port, 10, 1, 2))
        check(retry, hits=0, peer_misses=1, peer_imports=0, restores=1, spills=8)
        equal(report, "stale_retry", fallback, retry)
        assert reactor.request_json(target.port, "POST", "/drop_gpu") == {"dropped": True}
        local = target.request("cpu_retry", other)
        check(local, hits=0, peer_imports=0, restores=9, spills=0)
        equal(report, "cpu_retry", fallback, local)
        report["final"] = idle(target.port, True)
        report["donor_exports"] = idle(donor.port, True)["peer_exports"]
        assert report["donor_exports"] == report["final"]["peer_imports"] == 10
        for node in (target, donor):
            assert reactor.request_json(node.port, "POST", "/drain", status=202) == {"draining": True}
    report["worker_slots"] = evidence(target.report)
    report["skipped_prefill_tokens"] = len(seed) - report["worker_slots"]["import"]["prefill"]
    report["generated"] = {r["case"]: r["tokens"] for r in target.report["requests"]}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--model", default="mock")
    parser.set_defaults(mode="peer")
    args = parser.parse_args()
    if not __debug__:
        parser.error("this probe requires assertions")
    args.host = args.host.resolve(strict=True)
    args.worker = args.worker.resolve(strict=True)
    reactor.TIMEOUT = 15 if args.model == "mock" else 500
    print(json.dumps(run(args)))
