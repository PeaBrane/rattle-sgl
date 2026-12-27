"""Drive --serve-hicache with CPU checksum pages and explicit DMA barriers."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import struct
import subprocess
from typing import NamedTuple

from serving.compute_worker import COUNT, REPLY, _read_batch
from serving.driver import Mock
from tests.reactor import (
    HOST, IDLE, TIMEOUT, expected_tokens, finish, generate, listen_port, read_event,
    malformed_receipt, request_json, wait_metrics,
)


PAGES, WIDTH, LIMIT, CPU_PAGES = 256, 16, 8, 512
CONFIG = struct.Struct("<IIIII")
COPY = struct.Struct("<QQII")


class Move(NamedTuple):
    rid: int
    ticket: int
    gpu: int
    cpu: int

    def ack(self):
        return REPLY.pack(self.rid, self.ticket, 0, 0)


class Lane:
    def __init__(self, stack, listener, magic):
        link, _ = listener.accept()
        self.link = stack.enter_context(link)
        link.settimeout(TIMEOUT)
        self.reader = stack.enter_context(link.makefile("rb"))
        config = CONFIG.unpack(self.reader.read(CONFIG.size))
        assert config == (magic, PAGES, WIDTH, LIMIT, CPU_PAGES), config
        link.sendall(b"RDY3" + bytes([1]) * 16)

    def one(self):
        # Each barrier admits exactly one eligible request on this lane.
        count, = COUNT.unpack(self.reader.read(COUNT.size))
        assert count == 1, count

    def move(self, rid, *, gpu=None, cpu=None):
        self.one()
        op = Move(*COPY.unpack(self.reader.read(COPY.size)))
        assert op.rid == rid and op.ticket and op.gpu < PAGES and op.cpu < CPU_PAGES, op
        assert gpu is None or op.gpu == gpu, (op, gpu)
        assert cpu is None or op.cpu == cpu, (op, cpu)
        return op


class Device:
    def __init__(self, stack, listeners):
        self.gpu = Mock(PAGES, WIDTH)
        self.cpu = Mock(CPU_PAGES, WIDTH)
        self.compute = Lane(stack, listeners[0], 0x48433101)
        self.spill = Lane(stack, listeners[1], 0x48433102)
        self.restore = Lane(stack, listeners[2], 0x48433103)

    def forward(self, rid, start, tokens):
        self.compute.one()
        row, = _read_batch(self.compute.reader, 1, PAGES, WIDTH)
        assert (row.rid, row.start, row.tokens) == (rid, start, tokens), row
        token, = self.gpu.forward([row])
        self.compute.link.sendall(REPLY.pack(rid, row.ticket, token, 0))
        return row

    def complete(self, lane, op, prefix):
        # Validate the source at the last possible moment, including every
        # position of a page held across cancellation or unrelated work.
        state = 17
        expected = []
        for token in prefix:
            state = (state * 257 + token) % 65521
            expected.append(state)
        assert prefix and len(prefix) % WIDTH == 0
        gpu, cpu = self.gpu.kv[op.gpu], self.cpu.kv[op.cpu]
        source, destination = (gpu, cpu) if lane is self.spill else (cpu, gpu)
        assert source == expected[-WIDTH:], (op, source, expected[-WIDTH:])
        destination[:] = source
        lane.link.sendall(op.ack())

    def drop_gpu(self, port):
        wait_metrics(port, **IDLE, dma=0)
        assert request_json(port, "POST", "/drop_gpu") == {"dropped": True}
        for page in self.gpu.kv:
            page[:] = [-1] * WIDTH
        cache(port, [])


def cache(port, prefix):
    actual = request_json(port, "GET", "/cache")
    assert actual == [[i, prefix[i * WIDTH:(i + 1) * WIDTH]]
                      for i in range(len(prefix) // WIDTH)], actual


def stale(port, lane, op):
    before = request_json(port, "GET", "/metrics")
    lane.link.sendall(op.ack())
    after = wait_metrics(port, stale=before["stale"] + 1)
    assert after == {**before, "stale": before["stale"] + 1}, (before, after)


def cancel(port, rid, stream):
    assert request_json(port, "DELETE", f"/generate/{rid}") == {"cancelled": True}
    finish(stream, rid, "cancelled")


def last(stream, rid, prompt):
    assert read_event(stream) == {"id": rid, "token": expected_tokens(prompt, 1)[0]}
    finish(stream, rid, "length")


def check_roundtrip(port, dev):
    prompt = list(range(1000, 1031))
    outputs = expected_tokens(prompt, 3)
    prefix = prompt + outputs[:1]
    with generate(port, 1, prompt, 3) as stream:
        row = dev.forward(1, 0, prompt[:WIDTH])
        first = dev.spill.move(1, gpu=row.pages[0])
        cache(port, [])
        wait_metrics(port, dma=1, cpu_cached=0, pinned=1)
        dev.complete(dev.spill, first, prompt[:WIDTH])
        dev.forward(1, WIDTH, prompt[WIDTH:])
        assert read_event(stream) == {"id": 1, "token": outputs[0]}
        row = dev.forward(1, 31, outputs[:1])
        second = dev.spill.move(1, gpu=row.pages[1])
        assert second.cpu != first.cpu
        stale(port, dev.spill, first)
        cache(port, prompt[:WIDTH])
        wait_metrics(port, dma=1, cpu_cached=1, pinned=2)
        dev.complete(dev.spill, second, prefix)
        assert read_event(stream) == {"id": 1, "token": outputs[1]}
        dev.forward(1, 32, outputs[1:2])
        last(stream, 1, prefix + outputs[1:2])
    wait_metrics(port, **IDLE, dma=0, spills=2, restores=0, cpu_cached=2)
    cache(port, prefix)
    dev.drop_gpu(port)

    # The final page needs fresh logits even when its exact CPU image exists.
    with generate(port, 2, prefix, 1) as stream:
        restore = dev.restore.move(2, cpu=first.cpu)
        cache(port, [])
        dev.complete(dev.restore, restore, prefix[:WIDTH])
        row = dev.forward(2, WIDTH, prefix[WIDTH:])
        assert row.pages[0] == restore.gpu, row
        last(stream, 2, prefix)
    cache(port, prefix)
    append = prefix + [2000]
    with generate(port, 3, append, 1) as stream:
        dev.forward(3, 32, append[32:])
        last(stream, 3, append)
    wait_metrics(port, **IDLE, dma=0, spills=2, restores=1, cpu_cached=2)
    dev.drop_gpu(port)

    # Page two has the same tokens under a different parent. Both pages miss.
    fork = [3000, *prefix[1:], 3001]
    with generate(port, 4, fork, 1) as stream:
        for start in (0, WIDTH):
            end = start + WIDTH
            row = dev.forward(4, start, fork[start:end])
            op = dev.spill.move(4, gpu=row.pages[start // WIDTH])
            assert op.cpu not in (first.cpu, second.cpu), op
            dev.complete(dev.spill, op, fork[:end])
        dev.forward(4, 32, fork[32:])
        last(stream, 4, fork)
    wait_metrics(port, **IDLE, dma=0, spills=4, restores=1, cpu_cached=4, terminals=4)
    dev.drop_gpu(port)
    return prefix, first.cpu, second.cpu


def check_cancellation(port, dev, prefix, first, second):
    cold = list(range(4000, 4016))
    queued = list(range(5000, 5016))
    with generate(port, 5, prefix + [42], 1) as loading, generate(port, 6, cold, 1) as saving:
        restore = dev.restore.move(5, cpu=first)
        row = dev.forward(6, 0, cold)
        spill = dev.spill.move(6, gpu=row.pages[0])
        assert restore.gpu != spill.gpu and restore.cpu != spill.cpu
        wait_metrics(port, active=2, dma=2, inflight=2, pinned=2, committed=4)
        stale(port, dev.restore, spill)
        stale(port, dev.spill, restore)
        request_json(port, "POST", "/drop_gpu", status=409)
        with generate(port, 7, queued, 1) as waiting:
            row = dev.forward(7, 0, queued)
            assert row.pages[0] not in (spill.gpu, restore.gpu)
            wait_metrics(port, active=3, inflight=2, dma=2, pinned=3, committed=5)
            cancel(port, 7, waiting)
            wait_metrics(port, active=2, inflight=2, dma=2, pinned=2, committed=4)

        cancel(port, 5, loading)
        cancel(port, 6, saving)
        wait_metrics(port, active=2, inflight=2, dma=2, pinned=2, committed=4, cancelled=3)
        malformed_receipt(port, dev.restore.link, restore, token=0, eos=1)
        malformed_receipt(port, dev.spill.link, spill, token=1, eos=0)
        cache(port, [])
        with generate(port, 8, [6000], 1) as peer:
            row = dev.forward(8, 0, [6000])
            assert row.pages[0] not in (spill.gpu, restore.gpu)
            last(peer, 8, [6000])
        cache(port, [])
        dev.complete(dev.restore, restore, prefix[:WIDTH])
        wait_metrics(port, active=1, inflight=1, dma=1, pinned=1, committed=1, cpu_cached=4)
        request_json(port, "POST", "/drop_gpu", status=409)
        dev.complete(dev.spill, spill, cold)
    wait_metrics(port, **IDLE, dma=0, cpu_cached=4, terminals=8)
    cache(port, [])

    # Delayed duplicates must not complete the next generation in either lane.
    append = prefix + [42]
    with generate(port, 9, append, 1) as stream:
        a = dev.restore.move(9, cpu=first)
        stale(port, dev.restore, restore)
        dev.complete(dev.restore, a, prefix[:WIDTH])
        b = dev.restore.move(9, cpu=second)
        stale(port, dev.restore, a)
        cache(port, prefix[:WIDTH])
        dev.complete(dev.restore, b, prefix)
        row = dev.forward(9, 32, append[32:])
        assert row.pages[:2] == [a.gpu, b.gpu], row
        last(stream, 9, append)
    cache(port, prefix)
    dev.drop_gpu(port)
    with generate(port, 10, cold + [43], 1) as stream:
        row = dev.forward(10, 0, cold)
        retry = dev.spill.move(10, gpu=row.pages[0])
        stale(port, dev.spill, spill)
        cache(port, [])
        dev.complete(dev.spill, retry, cold)
        dev.forward(10, WIDTH, [43])
        last(stream, 10, cold + [43])
    cache(port, cold)
    return wait_metrics(port, **IDLE, dma=0, cpu_cached=5, terminals=10, cancelled=3, stale=8)


def check_drain(port, dev):
    dev.drop_gpu(port)
    prompt = list(range(7000, 7015))
    output = expected_tokens(prompt, 1)
    with generate(port, 11, prompt, 2) as stream:
        dev.forward(11, 0, prompt)
        assert read_event(stream) == {"id": 11, "token": output[0]}
        row = dev.forward(11, 15, output)
        held = dev.spill.move(11, gpu=row.pages[0])
        assert request_json(port, "POST", "/drain", status=202) == {"draining": True}
        with generate(port, 12, [8000], 1, status=503):
            pass
        cancel(port, 11, stream)
        wait_metrics(port, active=1, dma=1, pinned=1, committed=1, terminals=11, cancelled=4)
        cache(port, [])
        dev.complete(dev.spill, held, prompt + output)


def reject_mixed_workers(binary, mode, lanes, layout):
    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.socket()) for _ in range(lanes)]
        for listener in listeners:
            listener.bind((HOST, 0))
            listener.listen(1)
            listener.settimeout(TIMEOUT)
        ports = [str(listener.getsockname()[1]) for listener in listeners]
        process = subprocess.Popen([binary, mode, "0", *ports], stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for index, listener in enumerate(listeners):
                link = stack.enter_context(listener.accept()[0])
                link.settimeout(TIMEOUT)
                with link.makefile("rb") as reader:
                    assert len(reader.read(layout)) == layout
                worker = 2 if index == lanes - 1 else 1
                link.sendall(b"RDY3" + bytes([worker]) * 16)
            output, error = process.communicate(timeout=TIMEOUT)
            assert process.returncode != 0 and b"mixed worker incarnations" in error, error
            assert not output, "server listened on mismatched worker pools"
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=TIMEOUT)


def run(binary):
    reject_mixed_workers(binary, "--serve-hicache", 3, CONFIG.size)
    reject_mixed_workers(binary, "--serve-pd", 4, 16)
    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.socket()) for _ in range(3)]
        for listener in listeners:
            listener.bind((HOST, 0))
            listener.listen(1)
            listener.settimeout(TIMEOUT)
        ports = [str(listener.getsockname()[1]) for listener in listeners]
        process = subprocess.Popen(
            [binary, "--serve-hicache", "0", *ports, "--kv-events"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, bufsize=0,
        )
        try:
            dev = Device(stack, listeners)
            port = listen_port(process.stdout)
            wait_metrics(port, **IDLE, terminals=0, cancelled=0, stale=0, dma=0, cpu_cached=0)
            prefix, first, second = check_roundtrip(port, dev)
            idle = check_cancellation(port, dev, prefix, first, second)
            check_drain(port, dev)
            assert process.wait(timeout=TIMEOUT) == 0, process.returncode
            for lane in (dev.compute, dev.spill, dev.restore):
                assert lane.reader.read(1) == b"", "unexpected extra device work"
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=TIMEOUT)
            process.stdout.close()
    print("HiCache reactor passed, pre-drain metrics", json.dumps(idle, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    run(parser.parse_args().binary.resolve())
