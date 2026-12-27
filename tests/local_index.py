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
    def __init__(self, stack, binary, instance, ports, interval=0, *, crtc=False):
        self.instance = instance
        self.serial = 0
        self.proc = stack.enter_context(subprocess.Popen(
            [binary, "--crtc" if crtc else "--live", str(instance), str(interval), *map(str, ports)],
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

    def choose(self, prompt):
        print(*prompt, file=self.proc.stdin, flush=True)
        line = self.receive()
        if line == "unavailable":
            return None
        result = Choice(*map(int, line.split()))
        self.serial += 1
        assert result.rid == (self.instance << 32) + self.serial, result
        return result


@contextmanager
def host(binary, epoch, port=0, *, tier=False, lose_device=False):
    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.create_server((HOST, 0)))
                     for _ in range(3 if tier else 1)]
        for listener in listeners:
            listener.settimeout(TIMEOUT)
        ports = [str(listener.getsockname()[1]) for listener in listeners]
        mode = "--serve-hicache" if tier else "--serve"
        flags = ["--route-epoch", str(epoch)] if epoch else []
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


def replicas(binary, route, crtc):
    prompt = list(range(1000, 1033))
    with ExitStack() as stack:
        hosts = [stack.enter_context(host(binary, 10, tier=True)) for _ in range(2)]
        ports = [port for port, _ in hosts]
        a, b = (Index(stack, route, instance, ports, crtc=crtc) for instance in (1, 2))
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
                frame = request_json(port, "GET", "/routing")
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
        auto = Index(stack, route, 3, ports, interval=50, crtc=crtc)
        deadline = monotonic() + TIMEOUT
        while True:
            choice = auto.choose(prompt)
            if choice and choice.slot == warm and choice.gpu == 2:
                break
            assert monotonic() < deadline, choice
            sleep(0.01)


def restart(binary, route, crtc):
    prompt = list(range(100, 117))
    with ExitStack() as stack:
        with host(binary, 0) as (disabled, _):
            assert request_json(disabled, "GET", "/routing/v2" if crtc else "/routing", status=404) == {}
        with host(binary, 11) as (port, worker):
            index = Index(stack, route, 4, [port], crtc=crtc)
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


def replay(route):
    with ExitStack() as stack:
        server = stack.enter_context(socket.create_server((HOST, 0)))
        server.settimeout(TIMEOUT)
        index = Index(stack, route, 5, [server.getsockname()[1]])

        def respond(fields):
            conn, _ = server.accept()
            with conn:
                conn.settimeout(TIMEOUT)
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = conn.recv(1024)
                    assert chunk
                    data += chunk
                assert data.startswith(b"GET /routing HTTP/1.1\r\n")
                body = json.dumps(fields, separators=(",", ":"))
                conn.sendall(f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n{body}".encode())

        def check(frame, expected):
            index.sync(lambda: respond(frame))
            choice = index.choose([1])
            assert (choice and (choice.epoch, choice.seq, choice.queue)) == expected, choice

        good = [1, 16, 6, 10, 4, 0, 0]
        check(good, (6, 10, 4))
        check([1, 16, 6, 10, 0, 0, 0], (6, 10, 4))  # conflicting replay
        check([1, 16, 6, 9, 0, 0, 0], None)
        check(good, None)  # replay cannot renew a lost lease
        check([1, 16, 6, 44, 2, 0, 0], (6, 44, 2))
        check([1, 16, 7, 1, 0, 0, 0], (7, 1, 0))
        check([1, 16, 6, 99, 0, 0, 0], None)
        check([1, 16, 7, 2, 0, 1, 1, 9, 9], None)
        check([1, 32, 7, 3, 0, 0, 0], None)
        check([1, 16, 7, 4, 0, 1, 0], None)
        check([1, 16, 7, 5, 0, 0, 0], (7, 5, 0))


def wait_for_polls(port):
    # One frontend at a time. Its next GET starts only after applying the prior reply.
    before = request_json(port, "GET", "/routing")[3]
    deadline = monotonic() + TIMEOUT
    attempts = 0
    while True:
        sleep(0.05)
        attempts += 1
        polls = request_json(port, "GET", "/routing")[3] - before - attempts
        if polls >= 2:
            return
        assert monotonic() < deadline, (port, polls)


@contextmanager
def indexed(frontend, route, assets, ports, instance, *, tools=False, crtc=False):
    from tests.native_frontend import process

    with socket.socket() as reserved:
        reserved.bind((HOST, 0))
        client = reserved.getsockname()[1]
    flags = ["--qwen3-tools"] if tools else []
    if crtc:
        flags.append("--crtc")
    launcher = Path(assets) / f"route-{instance}"
    mode = "--crtc" if crtc else "--live"
    launcher.write_text(
        f'#!/bin/sh\n[ "$1" = "{mode}" ] || exit 64\nexec {shlex.quote(str(route))} "$@"\n'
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
              indexed(frontend, route, assets, [broken, spare], 82, crtc=True) as client,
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
    for compressed in (False, True):
        replicas(args.host, args.route, compressed)
        restart(args.host, args.route, compressed)
    replay(args.route)
    print("local route snapshots passed: isolated views, pressure, GPU/CPU, restart, replay")
    if args.frontend:
        native(args.host, args.route, args.frontend)
