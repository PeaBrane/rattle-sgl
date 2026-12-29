"""Two independent native route consumers, real serving reactors and checksum devices."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import select
import shlex
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import NamedTuple

from tests.reactor import (
    HOST, IDLE, TIMEOUT, Worker, complete_stream, expected_tokens, generate,
    listen_port, read_event, request_json, wait_metrics,
)
from tests.tier_reactor import Device, WIDTH, last


class Choice(NamedTuple):
    slot: int
    rid: int
    epoch: int
    seq: int
    gpu: int
    cpu: int
    queue: int


class Index:
    def __init__(self, stack, binary, instance, ports, interval=0, *, mode="--crtc"):
        self.instance = instance
        self.serial = 0
        self.proc = stack.enter_context(subprocess.Popen(
            [binary, mode, str(instance), str(interval), *map(str, ports)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        ))
        stack.callback(self.close)

    def close(self):
        self.proc.stdin.close()
        try:
            assert self.proc.wait(timeout=TIMEOUT) == 0
        except subprocess.TimeoutExpired:
            self.proc.kill()
            raise

    def receive(self):
        assert select.select([self.proc.stdout], [], [], TIMEOUT)[0], "index stalled"
        line = self.proc.stdout.readline()
        assert line.endswith("\n"), line
        return line.strip()

    def sync(self, serve=None):
        print("R", file=self.proc.stdin, flush=True)
        if serve:
            serve()
        assert self.receive() == "ok"

    def lookup(self, prompt):
        print(*prompt, file=self.proc.stdin, flush=True)
        line = self.receive()
        if line == "unavailable":
            return None
        fields = tuple(map(int, line.split()))
        self.serial += 1
        assert fields[1] == (self.instance << 32) + self.serial, fields
        return fields

    def choose(self, prompt):
        fields = self.lookup(prompt)
        return Choice(*fields) if fields is not None else None


@contextmanager
def host(binary, epoch, port=0, *, tier=False, lose_device=False, adaptive=False):
    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.create_server((HOST, 0)))
                     for _ in range(3 if tier else 1)]
        for listener in listeners:
            listener.settimeout(TIMEOUT)
        ports = [str(listener.getsockname()[1]) for listener in listeners]
        mode = "--serve-hicache" if tier else "--serve"
        flags = ["--route-epoch", str(epoch)] if epoch else []
        if adaptive:
            flags.append("--adaptive-routing")
        proc = stack.enter_context(subprocess.Popen(
            [binary, mode, str(port), *ports, "--kv-events", *flags],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, bufsize=0,
            stderr=subprocess.PIPE if lose_device else None,
        ))
        if tier:
            device = Device(stack, listeners)
        else:
            link, _ = listeners[0].accept()
            stack.enter_context(link)
            link.settimeout(TIMEOUT)
            device = Worker(link, stack.enter_context(link.makefile("rb")))
        actual = listen_port(proc.stdout)
        try:
            yield actual, device
            if lose_device:
                _, error = proc.communicate(timeout=TIMEOUT)
                assert proc.returncode != 0 and b"device link closed" in error, error
        finally:
            if proc.poll() is None:
                request_json(actual, "POST", "/drain", status=202)
            if not lose_device:
                assert proc.wait(timeout=TIMEOUT) == 0


def aggregate(port, worker, rid, prompt, start):
    with generate(port, rid, prompt, 1) as stream:
        row = worker.batch()[rid]
        assert (row.start, row.tokens) == (start, prompt[start:]), row
        complete_stream(worker, stream, row, expected_tokens(prompt, 1), len(prompt))
    wait_metrics(port, **IDLE)


def check_snapshots(port):
    # No concurrent polls or mutations here. Both host encodings share the
    # counter and expose the same tier membership, in arbitrary edge order.
    flat = request_json(port, "GET", "/routing")
    tree = request_json(port, "GET", "/routing/v2")
    assert (flat[0], tree[0]) == (1, 2)
    assert flat[1:3] == tree[1:3] and flat[3] + 1 == tree[3]
    assert flat[4:7] == tree[4:7]
    gpu, cpu = flat[5:7]
    assert len(flat) == 7 + gpu + cpu and len(tree) == 7 + 2 * (gpu + cpu)
    keys = tree[8::2]
    assert sorted(keys[:gpu]) == sorted(flat[7:7 + gpu])
    assert sorted(keys[gpu:]) == sorted(flat[7 + gpu:])
    return tree


def replicas(binary, route):
    prompt = list(range(1000, 1033))
    with ExitStack() as stack:
        hosts = [stack.enter_context(host(binary, 10, tier=True)) for _ in range(2)]
        ports = [port for port, _ in hosts]
        a, b = (Index(stack, route, instance, ports) for instance in (1, 2))
        assert a.choose(prompt) is None
        a.sync()
        b.sync()
        cold = b.choose(prompt)
        warm = 1 - cold.slot
        port, device = hosts[warm]
        with generate(port, 1, prompt, 1) as stream:
            for start in (0, WIDTH):
                end = start + WIDTH
                device.forward(1, start, prompt[start:end])
                move = device.spill.move(1)
                # No speculative publication of a DMA destination.
                frame = check_snapshots(port)
                assert frame[4:7] == [1, start // WIDTH, 0], frame
                device.complete(device.spill, move, prompt[:end])
            device.forward(1, 32, prompt[32:])
            last(stream, 1, prompt)
        a.sync()
        hit = a.choose(prompt)
        assert (hit.slot, hit.gpu, hit.cpu) == (warm, 2, 0), hit
        assert b.choose(prompt).slot == cold.slot
        assert a.choose(prompt[:-1]).gpu == 1
        assert a.choose([7, *prompt[1:]]).gpu == 0

        with generate(port, hit.rid, prompt, 1) as stream:
            wait_metrics(port, active=1, hits=32)
            a.sync()
            # Four units of pressure outweigh one eligible page.
            assert a.choose(prompt[:17]).slot == cold.slot
            device.forward(hit.rid, 32, prompt[32:])
            last(stream, hit.rid, prompt)
        a.sync()
        device.drop_gpu(port)
        assert check_snapshots(port)[5:7] == [0, 2]
        b.sync()
        stale, fresh = a.choose(prompt), b.choose(prompt)
        assert (stale.slot, stale.gpu, stale.cpu) == (warm, 2, 0)
        assert (fresh.slot, fresh.gpu, fresh.cpu) == (warm, 0, 2)
        # Despite a stale two-page GPU hint the worker must restore both CPU images.
        with generate(port, stale.rid, prompt, 1) as stream:
            for end in (WIDTH, 2 * WIDTH):
                move = device.restore.move(stale.rid)
                device.complete(device.restore, move, prompt[:end])
            device.forward(stale.rid, 32, prompt[32:])
            last(stream, stale.rid, prompt)
        wait_metrics(port, **IDLE, restores=2, hits=32)
        for local in (a, b):
            local.sync()
            result = local.choose(prompt)
            assert (result.slot, result.gpu, result.cpu) == (warm, 2, 0)
        auto = Index(stack, route, 3, ports, interval=50)
        deadline = monotonic() + TIMEOUT
        while True:
            choice = auto.choose(prompt)
            if choice and choice.slot == warm and choice.gpu == 2:
                break
            assert monotonic() < deadline, choice
            sleep(0.01)


def restart(binary, route):
    prompt = list(range(100, 117))
    with ExitStack() as stack:
        with host(binary, 0) as (disabled, _):
            for endpoint in ("/routing", "/routing/v2"):
                assert request_json(disabled, "GET", endpoint, status=404) == {}
        with host(binary, 11) as (port, worker):
            index = Index(stack, route, 4, [port])
            aggregate(port, worker, 1, prompt, 0)
            index.sync()
            hit = index.choose(prompt)
            assert hit.gpu == 1 and hit.epoch == 11
        with host(binary, 12, port) as (_, worker):
            # Index hasn't heard about the restart yet. Verify actual cold prefill.
            stale = index.choose(prompt)
            assert stale.gpu == 1 and stale.epoch == 11
            aggregate(port, worker, stale.rid, prompt, 0)
            wait_metrics(port, hits=0)
            index.sync()
            now = index.choose(prompt)
            assert now.epoch == 12 and now.gpu == 1
            aggregate(port, worker, now.rid, prompt, WIDTH)
            wait_metrics(port, hits=WIDTH)
        index.sync()
        assert index.choose(prompt) is None


def wait_for_polls(port):
    # One frontend at a time. Its next GET starts only after applying the prior reply.
    before = request_json(port, "GET", "/routing/v2")[3]
    deadline = monotonic() + TIMEOUT
    attempts = 0
    while True:
        sleep(0.05)
        attempts += 1
        polls = request_json(port, "GET", "/routing/v2")[3] - before - attempts
        if polls >= 2:
            return
        assert monotonic() < deadline, (port, polls)


@contextmanager
def indexed(frontend, route, assets, ports, instance, *, tools=False, crtc=False, adaptive=False):
    from tests.native_frontend import process

    with socket.socket() as reserved:
        reserved.bind((HOST, 0))
        client = reserved.getsockname()[1]
    flags = ["--qwen3-tools"] if tools else []
    if crtc:
        flags.append("--crtc")
    if adaptive:
        flags.append("--adaptive-routing")
    command = "--adaptive" if adaptive else "--crtc"
    launcher = Path(assets) / f"route-{instance}"
    launcher.write_text(
        f'#!/bin/sh\n[ "$1" = "{command}" ] || exit 64\nexec {shlex.quote(str(route))} "$@"\n'
    )
    launcher.chmod(0o700)
    with process(frontend, ",".join(map(str, ports)), str(client), "mock", assets,
                 launcher, str(instance), *flags) as proc:
        deadline = monotonic() + TIMEOUT
        while True:
            try:
                assert request_json(client, "GET", "/v1/models")["data"][0]["id"] == "mock"
                break
            except ConnectionRefusedError:
                assert proc.poll() is None and monotonic() < deadline
                sleep(0.02)
        for port in ports:
            wait_for_polls(port)
        assert request_json(client, "GET", "/ready") == {"status": "ready"}
        yield client
        assert proc.poll() is None


def adaptive_native(binary, route, frontend):
    from tests.native_frontend import fixture, start_client

    with ExitStack() as stack:
        assets = stack.enter_context(TemporaryDirectory())
        fixture(Path(assets))
        slow, a = stack.enter_context(host(binary, 31, adaptive=True))
        fast, b = stack.enter_context(host(binary, 32, adaptive=True))
        prompt = list(b"native prefix for two frontends")
        expected = expected_tokens(prompt, 1)
        assert WIDTH < len(prompt) < 2 * WIDTH
        # Only the slow worker has the first page. Hold its device receipt
        # so the actual host timing (including reactor delay) prices that hit.
        with generate(slow, 1, prompt, 1) as stream:
            row = a.batch()[1]
            sleep(0.20)
            complete_stream(a, stream, row, expected, len(prompt))
        wait_metrics(slow, **IDLE)
        ports = [slow, fast]

        def serve(instance, worker, start):
            with (indexed(frontend, route, assets, ports, instance, adaptive=True) as client,
                  start_client(client, prompt=prompt, max_tokens=1) as conn):
                row, = worker.batch().values()
                assert row.rid >> 32 == instance and row.start == start, row
                assert row.tokens == prompt[start:]
                worker.complete(row)
                with conn.getresponse() as response:
                    assert json.load(response)["choices"][0]["text"] == bytes(expected).decode()

        # One cold destination keeps the whole choice on fixed costs.
        assert request_json(fast, "GET", "/routing/v4")[8:13] == [0] * 5
        serve(86, a, WIDTH)
        wait_metrics(slow, **IDLE, hits=WIDTH, terminals=2)
        aggregate(fast, b, 1, list(b"different warmup"), 0)
        older, quicker = [request_json(port, "GET", "/routing/v4") for port in ports]
        assert older[9] > 2 * quicker[9] > 0, (older, quicker)
        # Identical query, same useful hit, now a lower cost to recompute.
        serve(87, b, 0)
        wait_metrics(fast, **IDLE, hits=0, terminals=2)
        wait_metrics(slow, **IDLE, hits=WIDTH, terminals=2)
    print("native adaptive routing passed cold fallback and measured recomputation")


def native(binary, route, frontend):
    from tests.native_frontend import fixture, start_client

    with ExitStack() as stack:
        assets = stack.enter_context(TemporaryDirectory())
        fixture(Path(assets))
        hosts = [stack.enter_context(host(binary, 9)) for _ in range(2)]
        ports = [port for port, _ in hosts]
        cold = Index(stack, route, 6, ports)
        cold.sync()
        prompt = list(b"native prefix for two frontends")
        warm = 1 - cold.choose(prompt).slot
        port, worker = hosts[warm]
        aggregate(port, worker, 1, prompt, 0)
        with indexed(frontend, route, assets, ports, 80, crtc=True) as client:
            with start_client(client, prompt=prompt, max_tokens=16, stream=True) as conn:
                row, = worker.batch().values()
                assert row.rid == (80 << 32) + 1 and row.start == WIDTH and row.tokens == prompt[WIDTH:]
                worker.complete(row)
                with conn.getresponse() as response:
                    assert read_event(response)["choices"][0]["text"]
                    held, = worker.batch().values()
            wait_metrics(port, inflight=1, cancelled=1, terminals=2)
            worker.complete(held)
            wait_metrics(port, **IDLE, cancelled=1, terminals=2)
        with (indexed(frontend, route, assets, ports, 81) as client,
              start_client(client, prompt=prompt, max_tokens=1) as conn):
            next_row, = worker.batch().values()
            assert next_row.rid >> 32 == 81 and next_row.start == WIDTH
            worker.complete(next_row)
            with conn.getresponse() as response:
                result = json.load(response)
                assert result["choices"][0]["text"] == bytes(expected_tokens(prompt, 1)).decode()
        wait_metrics(port, **IDLE, hits=32, terminals=3)
        spare = ports[1 - warm]
        wait_metrics(spare, **IDLE, terminals=0)

        # Break an accepted stream after one visible token. A second healthy
        # replica must never receive a retry of this partially served request.
        with (host(binary, 9, lose_device=True) as (broken, device),
              indexed(frontend, route, assets, [broken, spare], 82) as client,
              start_client(client, prompt=[66], max_tokens=2, stream=True) as conn):
            first, = device.batch().values()
            assert first.rid >> 32 == 82 and first.tokens == [66], first
            device.complete(first)
            with conn.getresponse() as response:
                assert read_event(response)["choices"][0]["text"] == bytes(expected_tokens([66], 1)).decode()
                held, = device.batch().values()
                assert held.rid == first.rid and held.ticket != first.ticket
                device.link.shutdown(socket.SHUT_WR)
                assert "error" in read_event(response)
                assert read_event(response) is None and not response.read()
        wait_metrics(spare, **IDLE, terminals=0)
    print("native route consumers passed: affinity, SSE disconnect, recovery and interruption without replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("route")
    parser.add_argument("--frontend")
    args = parser.parse_args()
    replicas(args.host, args.route)
    restart(args.host, args.route)
    print("local route snapshots passed: isolated views, pressure, GPU/CPU, wire parity, restart")
    if args.frontend:
        native(args.host, args.route, args.frontend)
        adaptive_native(args.host, args.route, args.frontend)
