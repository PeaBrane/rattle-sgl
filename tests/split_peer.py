"""Peer HiCache and cross-process lazy P/D on one live Rattle scheduler."""

import argparse
from collections import Counter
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


DECODE_DMA = ("spill", "restore")


def capture(listener, port, lane, arm, gate, stop):
    """Keep detached D copies separate from the serial P/D replay tape."""
    while not select.select([listener], [], [], 0.1)[0]:
        if stop.is_set():
            return
    with ExitStack() as stack:
        host, reader = reactor.accept_lane(stack, listener, timeout=500)
        config = _read_exact(reader, tier_device.CONFIG.size)
        worker, replies, ready = pd_replay.connect(stack, port, config)
        if lane < len(LANES):
            # Only the replay decoder omits the final CPU capacity word.
            arm["configs"][lane] = config[:CONFIG.size].hex()
        host.sendall(ready)
        while prefix := reader.read(COUNT.size):
            assert COUNT.unpack(prefix) == (1,)
            if lane >= len(LANES):
                copy = _read_exact(reader, tier_device.COPY.size)
                rid, ticket, gpu, cpu = tier_device.COPY.unpack(copy)
                worker.sendall(prefix + copy)
                reply = _read_exact(replies, REPLY.size)
                assert REPLY.unpack(reply) == (rid, ticket, 0, 0)
                arm["decode_copies"].append(dict(
                    op=DECODE_DMA[lane - len(LANES)], rid=rid, ticket=ticket, gpu=gpu, cpu=cpu,
                ))
                host.sendall(reply)
                continue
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
    if p == d:
        raise RuntimeError("prefill and decode require distinct GPUs")
    return {"peer": p, "prefill": p, "decode": d}


def serve(stack, args, report, donor=None, *, receiver=False):
    def device(mode, lanes, *flags):
        gpu = report["devices"].get(mode, "")
        proc = stack.enter_context(child(
            "env", f"CUDA_VISIBLE_DEVICES={gpu}", args.worker, "--model", args.model,
            "--mode", mode, *flags,
        ))
        report["pids"]["receiver" if receiver else mode] = proc.pid
        return device_ports(proc, lanes)

    if donor is not None and not receiver:
        decode, transfer, spill, restore = device("decode", 4)
    with socket.socket() as sock:
        sock.bind((reactor.HOST, 0))
        data = sock.getsockname()[1]
    listen = ("--peer-listen", f"{reactor.HOST}:{data}")
    arm = dict(requests=[], data=data)
    gate = ReplyGate()
    if donor is None:
        flag, epoch = "--serve-peer", "11"
        ports = device("peer", 5, *listen)
    elif receiver:
        flag, epoch = "--serve-peer", "13"
        ports = device("peer", 5, *listen, "--peer", f"{donor.port}={reactor.HOST}:{donor.report['data']}")
    else:
        flag, epoch = "--serve-split-peer", "12"
        ports = device("prefill", 7, *listen, "--decode-port", str(transfer),
                       "--peer", f"{donor.port}={reactor.HOST}:{donor.report['data']}")
        ports.extend((decode, spill, restore))
        arm.update(configs=[None] * len(LANES), batches=[], decode_copies=[])
        stop = Event()
        # P, D, P→D, D→P, D spill, D restore in host startup port order.
        indices = (0, 7, 1, 2, 8, 9)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(indices)))
        for lane, index in enumerate(indices):
            listener = reactor.listener(stack)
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


def drop_gpu(target):
    state = idle(target.port, True)
    assert state["decode_dma"] == 0, state
    assert reactor.request_json(target.port, "POST", "/drop_gpu") == {"dropped": True}
    assert reactor.request_json(target.port, "GET", "/cache") == []


def decode_trials(report, target, donor, seed, other):
    def compare_cold(case, prompt, **expected):
        oracle = donor.request(case, prompt)
        check(oracle, hits=0, restores=0, peer_imports=0)
        report["reference"][case] = oracle["tokens"]
        observed = target.request(case, prompt)
        check(observed, peer_imports=0, restores=0, decode_restores=1, decode_spills=0, **expected)
        equal(report, case, oracle, observed)

    # Three generated tokens complete the first page. P never had a full page.
    generated = target.request("generated", seed[64:77])
    check(generated, hits=0, restores=0, spills=0, pd_tokens=13, decode_spills=1)
    drop_gpu(target)
    compare_cold("decode_short", generated["prompt"] + generated["tokens"],
                 hits=0, local_prefills=1, pd_tokens=0, dp_pages=0, spills=0)

    # Warm the first page on P and D, then fill a whole second page locally on D.
    prompt = other[16:81]
    warm = target.request("warm", prompt[:17])
    check(warm, hits=0, restores=0, spills=1, pd_tokens=17, decode_spills=0)
    appended = target.request("full_append", prompt[:32])
    check(appended, hits=16, local_prefills=1, pd_tokens=0, dp_pages=0, decode_spills=1)
    drop_gpu(target)
    rewarm = target.request("rewarm", prompt[:17])
    check(rewarm, hits=0, restores=1, spills=0, pd_tokens=17, decode_restores=0)
    equal(report, "rewarm", warm, rewarm)
    # L1 covers [0,16), D CPU supplies [16,32). Only that latter page needs D→P.
    compare_cold("mixed_long", prompt, hits=16, local_prefills=0, dp_pages=1, pd_tokens=33, spills=2)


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
        "generated": ((0, 13), (13, 20), (0, 13), (0, 0)),
        "decode_short": ((0, 0), (16, 28), (0, 0), (0, 0)),
        "warm": ((0, 17), (17, 24), (0, 17), (0, 0)),
        "full_append": ((0, 0), (16, 39), (0, 0), (0, 0)),
        "rewarm": ((16, 17), (17, 24), (0, 17), (0, 0)),
        "mixed_long": ((32, 65), (65, 72), (32, 65), (16, 32)),
    }
    slots = {case: {lane: [] for lane in LANES} for case in spans}
    tables = {case: [] for case in spans}
    tickets = []
    for batch in arm["receipts"]:
        row, = batch["rows"]
        tickets.append(row["ticket"])
        case = arm["requests"][row["rid"] - 1]["case"]
        slots[case][batch["lane"]].extend(range(row["start"], row["start"] + row["count"]))
        table = tables[case]
        common = min(len(table), len(row["pages"]))
        assert table[:common] == row["pages"][:common], (case, table, row)
        table.extend(row["pages"][common:])
    assert tickets == sorted(set(tickets))
    for case, ranges in spans.items():
        for lane, span in zip(LANES, ranges, strict=True):
            assert slots[case][lane] == list(range(*span)), (case, lane, slots[case][lane])
    # Serial requests drain between cases. A detached spill uses its own ticket
    # as the wire ID, whereas the restore must identify the consuming request.
    operations = [
        ("import", 9, None), ("append", 10, None),
        ("generated", 0, None), ("decode_short", 0, "generated"),
        ("full_append", 1, None), ("mixed_long", 1, "full_append"),
    ]
    stored = {}
    for copy, (case, page, source) in zip(arm["decode_copies"], operations, strict=True):
        assert copy["ticket"] > 0 and copy["ticket"] not in tickets, copy
        tickets.append(copy["ticket"])
        assert copy["gpu"] == tables[case][page], (case, copy, tables[case])
        if source is None:
            assert copy["op"] == "spill" and copy["rid"] == copy["ticket"], copy
            stored[case] = copy["cpu"]
        else:
            assert copy["op"] == "restore" and copy["cpu"] == stored[source], copy
            assert arm["requests"][copy["rid"] - 1]["case"] == case, copy
    return {case: {lane: len(ids) for lane, ids in rows.items()} for case, rows in slots.items()}


def run(args):
    report = dict(checks={}, pids={}, model=Path(args.model).name, devices=device_ids(args.model))
    seed, other = prompts(args.model)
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
        check(imported, peer_imports=9, restores=9, hits=0, pd_tokens=157, dp_pages=0, decode_spills=1)
        equal(report, "import", first, imported)
        append = target.request("append", short)
        check(append, hits=160, local_prefills=1, pd_tokens=0, dp_pages=0, decode_spills=1)
        equal(report, "append", second, append)
        pulled = target.request("long", long)
        check(pulled, hits=176, dp_pages=2, pd_tokens=33, spills=2)
        equal(report, "long", third, pulled)
        report["cancel"] = cancel_copy(target, (*hint, 1), other)
        retry = target.request("stale_retry", other, hint=("peer", 12, donor.port, 10, 1, 2))
        check(retry, hits=0, peer_misses=1, peer_imports=0, restores=1, spills=8)
        equal(report, "stale_retry", fallback, retry)
        drop_gpu(target)
        local = target.request("cpu_retry", other)
        check(local, hits=0, peer_imports=0, restores=9, spills=0)
        equal(report, "cpu_retry", fallback, local)
        decode_trials(report, target, donor, seed, other)
        report["donor_exports"] = idle(donor.port, True)["peer_exports"]
        assert reactor.request_json(donor.port, "POST", "/drain", status=202) == {"draining": True}
        # A fresh receiver cannot use the cold oracle's CPU image. The
        # donor's 13-token prompt became a full page only during decode.
        drop_gpu(target)
        receiver = serve(stack, args, report, target, receiver=True)
        cold = next(row for row in donor.report["requests"] if row["case"] == "decode_short")
        remote = receiver.request("decode_export", cold["prompt"], hint=("peer", 13, target.port, 12, 0, 1))
        check(remote, hits=0, restores=1, peer_imports=1, peer_misses=0)
        equal(report, "decode_export", cold, remote)
        report["receiver"] = idle(receiver.port, True)
        report["final"] = idle(target.port, True)
        assert report["final"]["peer_exports"] == 1
        assert reactor.request_json(target.port, "GET", "/cache") == []
        assert report["final"]["decode_dma"] == 0
        assert report["final"]["decode_cpu_cached"] == report["final"]["decode_spills"] == 4
        assert report["final"]["decode_restores"] == 2
        assert report["donor_exports"] == report["final"]["peer_imports"] == 10
        for node in (target, receiver):
            assert reactor.request_json(node.port, "POST", "/drain", status=202) == {"draining": True}
    report["worker_slots"] = evidence(target.report)
    # The exact spans above catch recomputation. Also catch fragmenting
    # the same work into extra launches or transfers on this serial trace.
    dispatches = Counter(batch["lane"] for batch in target.report["receipts"])
    limits = {"prefill": 21, "decode": 84, "pd": 42, "dp": 3}
    assert dispatches <= Counter(limits), (dispatches, limits)
    report["dispatches"] = dict(dispatches)
    report["decode_copies"] = target.report["decode_copies"]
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
