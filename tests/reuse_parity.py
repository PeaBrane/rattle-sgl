"""Check remote tier reuse and demand-driven PD with fresh native processes."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import socket
from time import monotonic_ns

from serving.compute_worker import REPLY
from serving.pd_device import LANES
from tests import pd_replay, reactor
from tests.device_parity import MockTokenizer, watch_reply
from tests.native_device import device_ports
from tests.reactor_worker import child


WIDTH = 16
DOMAIN = 973


def prompts(model):
    if model == "mock":
        tokenizer = MockTokenizer()
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)

    def rows(product, count):
        table = f"Daily inventory of {product} in warehouse A.\n"
        table += "Date,Opening stock,Received,Shipped,Closing stock\n"
        table += "".join(
            f"2026-03-{i:02d},{100+i},10,9,{101+i}\n" for i in range(1, 25)
        )
        ids = tokenizer.encode(table, add_special_tokens=False)
        assert len(ids) >= count
        return ids[:count]

    return rows("notebooks", 157), rows("pencils", 152)


def idle(port, peer):
    expected = dict(dma=0, peer_pending=0) if peer else {}
    state = reactor.wait_metrics(port, **reactor.IDLE, **expected)
    assert state["stale"] == 0, state
    return state


class Trial:
    def __init__(self, args, port, gate, report):
        self.mock = args.model == "mock"
        self.peer = args.mode == "peer"
        self.port = port
        self.gate = gate
        self.report = report

    def consume(self, response, row, start):
        rid = row["rid"]
        for i in range(row["limit"]):
            event = reactor.read_event(response)
            if i == 0:
                row["ttft_ms"] = (monotonic_ns() - start) / 1e6
            assert event and event.get("id") == rid and "token" in event, (row["case"], event)
            row["tokens"].append(event["token"])
        reactor.finish(response, rid, "length")
        row["finish"] = "length"
        row["elapsed_ms"] = (monotonic_ns() - start) / 1e6
        if self.mock:
            assert row["tokens"] == reactor.expected_tokens(row["prompt"], row["limit"]), row

    def request(self, case, prompt, limit=8, *, hint=(), cancel=False):
        before = idle(self.port, self.peer)
        rid = before["terminals"] + 1
        tokens = []
        row = dict(case=case, rid=rid, prompt=prompt, limit=limit, hint=hint, tokens=tokens)
        self.report["requests"].append(row)
        body = " ".join(map(str, (*hint, limit, *prompt))).encode("ascii")
        start = monotonic_ns()
        with ExitStack() as stack:
            if cancel:
                stack.enter_context(self.gate.pause(imported=True))
            response = stack.enter_context(reactor.request(
                self.port, "POST", f"/generate/{rid}", body=body,
            ))
            if cancel:
                row["import_receipt"] = self.gate.wait()
                reactor.cancel(self.port, rid, response)
                row["finish"] = "cancelled"
                held = row["held"] = reactor.request_json(self.port, "GET", "/metrics")
                assert held["peer_pending"] == 1, held
            else:
                self.consume(response, row, start)
        after = row["after"] = idle(self.port, self.peer)
        assert after["terminals"] == rid and after["cancelled"] == before["cancelled"] + cancel
        row["delta"] = {key: value - before.get(key, 0) for key, value in after.items()}
        if cancel:
            with reactor.generate(self.port, rid, prompt, limit, status=409):
                pass
        return row

    def competing_pull(self, prompt):
        before = idle(self.port, False)
        rid = before["terminals"] + 1
        limit, shared = 8, 336
        pins = shared // WIDTH
        demand = (len(prompt) + limit - 2) // WIDTH + 1
        stopped = dict(case="cancel_pull", rid=rid, prompt=prompt, limit=limit, tokens=[])
        retry = dict(case="recovery", rid=rid + 1, prompt=prompt, limit=limit, tokens=[])
        self.report["requests"].extend([stopped, retry])
        with ExitStack() as stack:
            with self.gate.pause(), reactor.generate(self.port, rid, prompt, limit) as stream:
                assert self.gate.held.wait(15), "missing reverse copy receipt"
                stopped["held"] = reactor.wait_metrics(
                    self.port, active=1, inflight=1, pinned=pins, committed=demand,
                    hits=before["hits"] + shared,
                )
                start = monotonic_ns()
                reader = stack.enter_context(reactor.generate(self.port, rid + 1, prompt, limit))
                # Both readers pin the same prefix. Only their unallocated suffixes
                # are charged twice, even after the first stream has terminated.
                both = dict(active=2, waiting=0, inflight=1, pinned=pins, committed=2 * demand - pins,
                            hits=before["hits"] + 2 * shared, dp_pages=before["dp_pages"])
                stopped["joined"] = reactor.wait_metrics(self.port, **both, terminals=rid - 1)
                reactor.cancel(self.port, rid, stream)
                stopped["finish"] = "cancelled"
                stopped["after_stop"] = reactor.wait_metrics(
                    self.port, **both, terminals=rid, cancelled=before["cancelled"] + 1,
                )
            self.consume(reader, retry, start)
        after = retry["after"] = idle(self.port, False)
        assert after["terminals"] == rid + 1 and after["cancelled"] == before["cancelled"] + 1
        assert after["dp_pages"] - before["dp_pages"] == 2
        assert after["pd_tokens"] - before["pd_tokens"] == len(prompt) - shared
        with reactor.generate(self.port, rid, prompt, limit, status=409):
            pass
        return retry


@contextmanager
def server(args, report, name, flag, *, epoch=0, donor=None):
    arm = report["arms"][name] = dict(flag=flag, requests=[])
    peer = args.mode == "peer"
    with ExitStack() as stack:
        options, flags = [], []
        if peer:
            with socket.socket() as sock:
                sock.bind((reactor.HOST, 0))
                data = sock.getsockname()[1]
            options = ["--peer-listen", f"{reactor.HOST}:{data}"]
            if donor:
                options += ["--peer", f"{donor.port}={reactor.HOST}:{donor.report['data']}"]
            arm.update(data=data, epoch=epoch)
            flags = ["--route-epoch", str(epoch), "--peer-domain", str(DOMAIN)]
        worker = stack.enter_context(child(
            args.worker, "--model", args.model, "--mode", args.mode, *options,
        ))
        ports = device_ports(worker, 5 if peer else 4)
        if not peer:
            stack.enter_context(pd_replay.record(ports, arm))
        # Gate the pull acknowledgement, never the model output. The real
        # transfer finishes before Stop, and the host must still await its receipt.
        gate = stack.enter_context(watch_reply(ports, 3))
        host = stack.enter_context(child(
            args.binary, flag, "0", *map(str, ports), "--kv-events", *flags,
        ))
        port = reactor.listen_port(host.stdout)
        arm["port"] = port
        yield Trial(args, port, gate, arm)
        arm["final"] = idle(port, peer)
        assert reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}
    arm.update(host_exit=host.returncode, worker_exit=worker.returncode)
    if not peer:
        pd_replay.summarize(arm)
        check_pd_receipts(arm)


def check(row, **expected):
    actual = {key: row["delta"][key] for key in expected}
    assert actual == expected, (row["case"], actual, expected)


def equal(report, name, first, second):
    assert first["prompt"] == second["prompt"] and first["limit"] == second["limit"]
    passed = first["tokens"] == second["tokens"]
    report["checks"][name] = passed
    if not passed:
        report["first_difference"] = next(
            dict(index=i, reference=a, observed=b)
            for i, (a, b) in enumerate(zip(first["tokens"], second["tokens"], strict=True)) if a != b
        )
    assert passed, (name, first["tokens"], second["tokens"])


def peer_trials(args, report, seed, other):
    pages = (len(seed) - 1) // WIDTH
    with server(args, report, "cold", "--serve-peer", epoch=11) as control:
        cold = control.request("cold", seed)
        check(cold, hits=0, restores=0, peer_imports=0)
    with server(args, report, "donor", "--serve-peer", epoch=12) as donor:
        repeated = donor.request("cold_repeat", seed)
        check(repeated, hits=0, restores=0, peer_imports=0)
        equal(report, "cold_repeat", cold, repeated)
        fallback = donor.request("fallback_reference", other)
        with server(args, report, "receiver", "--serve-peer", epoch=13, donor=donor) as target:
            hint = ("peer", 13, donor.port, 12, 0, pages)
            stopped = target.request("cancel_import", seed, hint=hint, cancel=True)
            check(stopped, peer_imports=0, restores=0)
            before = idle(donor.port, True)
            imported = target.request("recovery", seed, hint=hint)
            check(imported, hits=0, peer_imports=pages, restores=pages, peer_misses=0)
            after = idle(donor.port, True)
            assert after["peer_exports"] - before["peer_exports"] == pages
            equal(report, "peer_recovery", cold, imported)
            local = target.request("local", seed)
            check(local, hits=pages * WIDTH, peer_imports=0, restores=0)
            equal(report, "local", cold, local)
            missed = target.request("stale_epoch", other, hint=("peer", 13, donor.port, 11, 0, 1))
            check(missed, peer_imports=0, peer_misses=1, restores=0)
            equal(report, "stale_fallback", fallback, missed)
            report["peer_slots_restored"] = imported["delta"]["restores"] * WIDTH


def expected_steps(request, lazy):
    case = request["case"]
    if lazy:
        for start in {"long": (144, 160), "cancel_pull": (320,), "recovery": (320,)}.get(case, ()):
            yield "dp", start, WIDTH
    if case == "cancel_pull":
        return
    length = len(request["prompt"])
    hit = {"append": 160, "long": 176, "recovery_reference": 336, "recovery": 336}.get(case, 0)
    if lazy and case == "append":
        yield "decode", hit, length - hit
    else:
        for start in range(hit, length, 128):
            count = min(128, length - start)
            yield "prefill", start, count
            yield "pd", start, count
    for start in range(length, length + request["limit"] - 1):
        yield "decode", start, 1
        if not lazy and (start + 1) % WIDTH == 0:
            yield "dp", start + 1 - WIDTH, WIDTH


def check_pd_receipts(arm):
    lazy = arm["flag"] == "--serve-pd"
    expected = ((r, *step) for r in arm["requests"] for step in expected_steps(r, lazy))
    copies = arm["copy_ranges"] = []
    # Each image records the physical slot and token that produced every valid
    # position. An append may overwrite an old private tail, never its prefix.
    images = {"prefill": [], "decode": []}
    ticket = 0
    for step, batch in zip(expected, pd_replay.decoded(arm), strict=True):
        request, lane, start, count = step
        index, _, (row,), reply = batch
        actual = row.rid, LANES[index], row.start, len(row.tokens)
        assert actual == (request["rid"], lane, start, count), (actual, step)
        assert row.ticket > ticket, row
        ticket = row.ticket
        end = start + count
        history = request["prompt"] + request["tokens"]
        assert row.tokens == history[start:end], row
        assert len(row.pages) == (end + WIDTH - 1) // WIDTH, row
        slots = [(row.pages[i // WIDTH] * WIDTH + i % WIDTH, history[i]) for i in range(end)]
        target = lane
        if lane in ("pd", "dp"):
            source, target = ("prefill", "decode") if lane == "pd" else ("decode", "prefill")
            assert REPLY.unpack(reply) == (row.rid, ticket, 0, 0)
            copies.append(dict(rid=row.rid, lane=lane, ticket=ticket, start=start, count=count,
                               pages=row.pages[start // WIDTH:]))
            assert images[source][:end] == slots, ("copy source", actual, row.pages)
        assert images[target][:start] == slots[:start], ("consumed prefix", actual, row.pages)
        if request["finish"] != "cancelled":
            images[target] = slots
    if lazy:
        held, retry = [copy for copy in copies if copy["lane"] == "dp" and copy["start"] == 320]
        assert held["pages"] == retry["pages"] and retry["ticket"] > held["ticket"]


def pd_trials(args, report, seed, suffix):
    eager = "--serve-pd-eager"
    with server(args, report, "eager", eager) as control:
        first = control.request("seed", seed, 12)
        short = seed + first["tokens"]
        append = control.request("append", short)
        long = short + append["tokens"] + suffix
        extended = control.request("long", long)
        recovery = long + extended["tokens"] + suffix[:32]
        reference = control.request("recovery_reference", recovery)
        check(first, hits=0, pd_tokens=157, dp_pages=1)
        check(append, hits=160, pd_tokens=9, dp_pages=1)
        check(extended, hits=176, pd_tokens=153, dp_pages=1)
    controls = []
    for name in ("cold", "cold_repeat"):
        with server(args, report, name, eager) as control:
            row = control.request(name, long)
            check(row, hits=0, pd_tokens=len(long))
            controls.append(row)
    equal(report, "cold_repeat", *controls)
    equal(report, "eager_vs_cold", controls[0], extended)
    with server(args, report, "lazy", "--serve-pd") as candidate:
        repeated = candidate.request("seed", seed, 12)
        check(repeated, hits=0, pd_tokens=157, dp_pages=0)
        equal(report, "seed", first, repeated)
        local = candidate.request("append", short)
        check(local, hits=160, local_prefills=1, pd_tokens=0, dp_pages=0)
        equal(report, "append", append, local)
        pulled = candidate.request("long", long)
        check(pulled, hits=176, pd_tokens=153, dp_pages=2)
        equal(report, "lazy_vs_cold", controls[0], pulled)
        retry = candidate.competing_pull(recovery)
        equal(report, "recovery", reference, retry)
    for name in ("eager", "lazy"):
        arm = report["arms"][name]
        # Restrict matched work to the three requests preceding fault injection.
        totals = {lane: sum(row["count"] for batch in arm["receipts"] if batch["lane"] == lane
                            for row in batch["rows"] if row["rid"] <= 3) for lane in ("pd", "dp")}
        stats = arm["requests"][2]["after"]
        assert totals == {"pd": stats["pd_tokens"], "dp": WIDTH * stats["dp_pages"]}, totals
        arm["matched_transfer_slots"] = totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=["peer", "pd"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("parity checks require assertions")
    args.binary = args.binary.resolve(strict=True)
    args.worker = args.worker.resolve(strict=True)
    reactor.TIMEOUT = 500 if args.model != "mock" else 15
    report = dict(mode=args.mode, model=Path(args.model).name, passed=False, checks={}, arms={},
                  oracle="Exact generated IDs. BF16 can depend on chunk shape. Logits are not compared.",
                  timing="Loopback with receipt relays, single samples, excludes worker startup")
    try:
        run = peer_trials if args.mode == "peer" else pd_trials
        run(args, report, *prompts(args.model))
        report["passed"] = True
    except BaseException as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["checks"]))


if __name__ == "__main__":
    main()
