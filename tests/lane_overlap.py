"""Withhold real checksum receipts to test independent host progress.

The barriers establish scheduling opportunities, not concurrent GPU execution
or a speedup. Run with --worker for the native checksum device.
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import sys

from serving import pd_device, tier_device
from serving.compute_worker import CONFIG, COUNT, REPLY, _read_batch, _read_exact
from tests.native_device import MODES, device_ports
from tests.reactor import (
    HOST, IDLE, TIMEOUT, expected_tokens, finish, generate, listen_port, read_event,
    request_json, wait_metrics,
)
from tests.reactor_worker import child
from tests.tier_reactor import cache, cancel, last


class Lane:
    """Drive one socket pair synchronously, forwarding the original frame bytes."""

    def __init__(self, stack, listener, target, config, name):
        self.name = name
        self.host = stack.enter_context(listener.accept()[0])
        self.host.settimeout(TIMEOUT)
        self.plans = stack.enter_context(self.host.makefile("rb"))
        self.device = stack.enter_context(socket.create_connection((HOST, target), TIMEOUT))
        self.replies = stack.enter_context(self.device.makefile("rb"))
        self.device.sendall(_read_exact(self.plans, config.size))
        self.host.sendall(_read_exact(self.replies, 20))
        self.pending = None
        self.count = 0
        self.frame = bytearray()

    def read(self, size):
        data = _read_exact(self.plans, size)
        self.frame.extend(data)
        return data

    def step(self, rid, start=None, tokens=None, *, hold=False):
        assert self.pending is None, self.name
        self.frame.clear()
        count, = COUNT.unpack(self.read(COUNT.size))
        assert count == 1, (self.name, count)
        if self.name in ("spill", "restore"):
            row, = tier_device._read_copies(self, count, self.name == "restore")
        else:
            row, = _read_batch(self, count, tier_device.PAGES, tier_device.WIDTH)
            assert (row.start, row.tokens) == (start, tokens), (self.name, row)
        assert row.rid == rid, (self.name, row)
        self.device.sendall(self.frame)
        self.pending = _read_exact(self.replies, REPLY.size)
        identity, ticket, token, eos = REPLY.unpack(self.pending)
        assert (identity, ticket, eos) == (rid, row.ticket, 0), self.name
        if self.name in ("pd", "dp", "spill", "restore"):
            assert token == 0, self.name
        self.count += 1
        if not hold:
            self.release()
        return row

    def release(self):
        assert self.pending is not None, self.name
        self.host.sendall(self.pending)
        self.pending = None


def drain(port):
    assert request_json(port, "POST", "/drain", status=202) == {"draining": True}
    with generate(port, 99, [999], 1, status=503):
        pass


def split(port, p, d, pd, dp):
    prompt = list(range(1000, 1015))
    first = expected_tokens(prompt, 1)
    prefix = prompt + first
    peer = prefix + [2000]
    fork = prefix + [3000]
    outputs = expected_tokens(peer, 8)
    with ExitStack() as streams:
        owner = streams.enter_context(generate(port, 1, prompt, 4))
        table = p.step(1, 0, prompt).pages
        assert pd.step(1, 0, prompt).pages == table
        assert read_event(owner) == {"id": 1, "token": first[0]}
        assert d.step(1, 15, first).pages == table
        assert dp.step(1, 0, prefix, hold=True).pages == table
        cache(port, [])

        # The same prefix is still private on D. A second writer needs
        # independent pages until its own P -> D receipt makes it reusable.
        stream = streams.enter_context(generate(port, 2, peer, 8))
        pages = p.step(2, 0, peer).pages
        assert set(table).isdisjoint(pages)
        assert pd.step(2, 0, peer).pages == pages
        assert read_event(stream) == {"id": 2, "token": outputs[0]}
        assert d.step(2, 17, outputs[:1], hold=True).pages == pages
        cache(port, prefix)

        warm = streams.enter_context(generate(port, 3, fork, 1))
        shared = p.step(3, 16, fork[16:]).pages
        assert shared[0] == pages[0]
        assert pd.step(3, 16, fork[16:], hold=True).pages == shared
        other = streams.enter_context(generate(port, 4, [4000], 1))
        private = p.step(4, 0, [4000], hold=True).pages
        distinct = table + pages + shared[1:] + private
        assert len(set(distinct)) == len(distinct) == 5, distinct
        peak = wait_metrics(port, active=4, inflight=4, pinned=5, committed=6, hits=16,
                            terminals=0, waiting=0)
        cancel(port, 1, owner)
        wait_metrics(port, inflight=4, pinned=5, committed=6, cancelled=1, terminals=1)

        # Decode alone can finish the entire stream while P and both copies
        # have unacknowledged tickets, including the cancelled reverse copy.
        d.release()
        for i in range(1, len(outputs)):
            if i > 1:
                assert d.step(2, 16 + i, outputs[i - 1:i]).pages == pages
            assert read_event(stream) == {"id": 2, "token": outputs[i]}
        finish(stream, 2, "length")
        blocked = wait_metrics(port, active=3, inflight=3, pinned=4, committed=5, terminals=2)
        p.release()
        wait_metrics(port, active=3, inflight=2, pinned=4, committed=5)
        dp.release()
        wait_metrics(port, active=2, inflight=1, pinned=3, committed=3, terminals=2)
        cache(port, prefix)
        pd.release()
        last(warm, 3, fork)
        assert pd.step(4, 0, [4000]).pages == private
        last(other, 4, [4000])
    idle = wait_metrics(port, **IDLE, terminals=4, cancelled=1, stale=0, hits=16)

    # All pins are gone. The acknowledged peer page must survive retirement
    # of the cancelled writer and still support a fresh fork during drain.
    with generate(port, 5, prefix + [5000], 1) as recovery:
        table = p.step(5, 16, [5000]).pages
        assert table[0] == pages[0]
        assert pd.step(5, 16, [5000], hold=True).pages == table
        drain(port)
        draining = wait_metrics(port, active=1, inflight=1, pinned=2, committed=2,
                                terminals=4, cancelled=1, stale=0, hits=32)
        pd.release()
        last(recovery, 5, prefix + [5000])
    return dict(peak=peak, peer_finished=blocked, idle=idle, draining=draining)


def tier(port, compute, spill, restore):
    prefix = list(range(5000, 5016))
    cold = list(range(6000, 6016))
    with generate(port, 1, prefix, 1) as seed:
        page, = compute.step(1, 0, prefix).pages
        image = spill.step(1)
        assert image.gpu == page
        last(seed, 1, prefix)
    wait_metrics(port, **IDLE, dma=0, cpu_cached=1, spills=1, restores=0)
    assert request_json(port, "POST", "/drop_gpu") == {"dropped": True}

    with ExitStack() as streams:
        saving = streams.enter_context(generate(port, 2, cold, 1))
        page, = compute.step(2, 0, cold).pages
        write = spill.step(2, hold=True)
        assert write.gpu == page and write.cpu != image.cpu
        loading = streams.enter_context(generate(port, 3, prefix + [10], 1))
        read = restore.step(3, hold=True)
        assert read.cpu == image.cpu and read.gpu != write.gpu
        retry = prefix + [20]
        waiting = streams.enter_context(generate(port, 4, retry, 8))
        wait_metrics(port, active=3, inflight=2, dma=2, committed=5, pinned=2)
        cancel(port, 3, loading)
        request_json(port, "POST", "/drop_gpu", status=409)

        # A reader of the same CPU image must wait. Unrelated compute can
        # finish eight tokens while both copy leases remain outstanding.
        outputs = expected_tokens([7000], 8)
        with generate(port, 5, [7000], 8) as stream:
            peer = compute.step(5, 0, [7000], hold=True).pages
            assert set(peer).isdisjoint((read.gpu, write.gpu))
            peak = wait_metrics(port, active=4, waiting=0, inflight=3, dma=2, pinned=3,
                                committed=6, terminals=2, cancelled=1)
            compute.release()
            for i, token in enumerate(outputs):
                if i:
                    assert compute.step(5, i, outputs[i - 1:i]).pages == peer
                assert read_event(stream) == {"id": 5, "token": token}
            finish(stream, 5, "length")
        blocked = wait_metrics(port, active=3, inflight=2, dma=2, pinned=2, committed=5,
                               spills=1, restores=0, cpu_cached=1, terminals=3)
        cache(port, [])
        restore.release()
        current = restore.step(4, hold=True)
        assert current.cpu == read.cpu and current.ticket != read.ticket
        assert current.gpu != write.gpu
        wait_metrics(port, active=2, inflight=2, dma=2, pinned=2, committed=3, restores=0)
        restore.release()
        outputs = expected_tokens(retry, 8)
        for i, token in enumerate(outputs):
            row = compute.step(4, 16 + i, outputs[i - 1:i] if i else retry[16:])
            assert row.pages[0] == current.gpu and write.gpu not in row.pages
            assert read_event(waiting) == {"id": 4, "token": token}
        finish(waiting, 4, "length")
        cache(port, prefix)
        cancel(port, 2, saving)
        wait_metrics(port, active=1, inflight=1, dma=1, pinned=1, committed=1,
                     terminals=5, cancelled=2, spills=1, restores=1, cpu_cached=1)
        spill.release()
    idle = wait_metrics(port, **IDLE, dma=0, spills=1, restores=1, cpu_cached=1,
                        terminals=5, cancelled=2, hits=0, stale=0)
    cache(port, prefix)
    # A cancelled spill cannot supply the retry. Drain must still let this
    # accepted request submit its final compute after the fresh spill.
    with generate(port, 6, cold + [30], 1) as retrying:
        page, = compute.step(6, 0, cold).pages
        fresh = spill.step(6, hold=True)
        assert fresh.gpu == page and fresh.ticket != write.ticket
        drain(port)
        draining = wait_metrics(port, active=1, inflight=1, dma=1, pinned=1, committed=2,
                                spills=1, restores=1, terminals=5, cpu_cached=1)
        spill.release()
        assert compute.step(6, 16, [30]).pages[0] == page
        last(retrying, 6, cold + [30])
    return dict(peak=peak, peer_finished=blocked, idle=idle, draining=draining)


def run(binary, worker, mode):
    flag, count = MODES[mode]
    module = pd_device if mode == "pd" else tier_device
    command = [worker, "--mode", mode] if worker else [sys.executable, "-B", "-m", module.__name__]
    with child(*command, "--model", "mock") as device, ExitStack() as stack:
        targets = device_ports(device, count)
        listeners = [stack.enter_context(socket.socket()) for _ in targets]
        for listener in listeners:
            listener.bind((HOST, 0))
            listener.listen(1)
            listener.settimeout(TIMEOUT)
        ports = [str(listener.getsockname()[1]) for listener in listeners]
        host = stack.enter_context(child(binary, flag, "0", *ports, "--kv-events"))
        config = CONFIG if mode == "pd" else tier_device.CONFIG
        lanes = [Lane(stack, listener, target, config, name) for listener, target, name
                 in zip(listeners, targets, module.LANES, strict=True)]
        port = listen_port(host.stdout)
        report = (split if mode == "pd" else tier)(port, *lanes)
        for lane in lanes:
            assert lane.pending is None and lane.plans.read(1) == b"", lane.name
        report["receipts"] = {lane.name: lane.count for lane in lanes}
        return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--worker", type=Path, help="native sgl-executor for checksum storage")
    args = parser.parse_args()
    worker = args.worker.resolve() if args.worker else None
    reports = {mode: run(args.binary.resolve(), worker, mode) for mode in ("pd", "tier")}
    print(json.dumps(reports, sort_keys=True))
