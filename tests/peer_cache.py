"""Peer-cache checks with two native checksum workers and optional HTTP ingress."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import NamedTuple

from tests import reactor
from tests.crtc import key, poll, response, tokens
from tests.device_parity import watch_reply
from tests.local_index import Index
from tests.native_device import device_ports
from tests.native_frontend import fixture, process, start_client
from tests.reactor import HOST, TIMEOUT, check_events, expected_tokens, request_json, wait_metrics
from tests.reactor_worker import child, sample
from tests.tier_reactor import WIDTH


DOMAIN = 973
LIMIT = 8


class Node:
    def __init__(self, stack, host, worker, epoch, lane, local, remote, *, split=False):
        self.epoch = epoch
        self.port, data = (sock.getsockname()[1] for sock in local)
        other, peer = remote
        flags = []
        if split:
            decoder = stack.enter_context(child(worker, "--mode", "decode", "--model", "mock"))
            decode, transfer = device_ports(decoder, 2)
            flags = ["--decode-port", str(transfer)]
        local[1].close()
        self.device = stack.enter_context(child(
            worker, "--mode", "prefill" if split else "peer", "--model", "mock", *flags,
            "--peer-listen", f"{HOST}:{data}",
            "--peer", f"{other}={HOST}:{peer}",
        ))
        ports = device_ports(self.device, 7 if split else 5)
        if split:
            ports.append(decode)
        self.gate = stack.enter_context(watch_reply(ports, lane))
        local[0].close()
        self.process = stack.enter_context(child(
            host, "--serve-split-peer" if split else "--serve-peer", str(self.port),
            *map(str, ports), "--route-epoch", str(epoch),
            "--peer-domain", str(DOMAIN), "--kv-events",
        ))
        assert reactor.listen_port(self.process.stdout) == self.port

    def idle(self, **expected):
        return wait_metrics(self.port, **reactor.IDLE, dma=0, peer_pending=0, **expected)

    def drain(self):
        assert request_json(self.port, "POST", "/drain", status=202) == {"draining": True}

    def snapshot(self):
        version, width, epoch, seq, queue, gpu, cpu, domain, *edges = request_json(
            self.port, "GET", "/routing/v3",
        )
        assert (version, width, epoch, domain) == (3, WIDTH, self.epoch, DOMAIN)
        assert seq > 0 and len(edges) == 2 * (gpu + cpu)
        pairs = list(zip(edges[::2], edges[1::2], strict=True))
        return queue, set(pairs[:gpu]), set(pairs[gpu:])

    def hinted(self, rid, prompt, donor, start=0, end=1, *, epoch=None, source=None):
        fields = ["peer", epoch or self.epoch, donor.port, source or donor.epoch,
                  start, end, LIMIT, *prompt]
        return reactor.request(self.port, "POST", f"/generate/{rid}",
                               body=" ".join(map(str, fields)).encode("ascii"))


class Choice(NamedTuple):
    slot: int
    rid: int
    epoch: int
    seq: int
    gpu: int
    cpu: int
    queue: int
    donor: int
    donor_epoch: int
    start: int
    end: int


class PeerIndex(Index):
    def __init__(self, stack, route, *ports):
        self.proc = stack.enter_context(subprocess.Popen(
            [route, "--peer", "41", "0", *map(str, ports)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        ))
        stack.callback(self.close)

    def choose(self, prompt, serve=None):
        self.sync(serve)
        print(*prompt, file=self.proc.stdin, flush=True)
        return Choice(*map(int, self.receive().split()))


def prefer_local(route):
    with ExitStack() as stack:
        servers = [reactor.listener(stack) for _ in range(3)]
        index = PeerIndex(stack, route, *(s.getsockname()[1] for s in servers))
        path = tuple(range(1, 64))
        # Visit the cold worker first. The second worker already has a
        # local CPU prefix. The third is a busy, exportable source.
        start = key(path[:1]) % 3
        edges = [(key(path[:i]), key(path[:i + 1])) for i in range(len(path))]
        # In the second case one queued request exactly offsets the
        # transfer surcharge for eight pages. Prefer the local route.
        for seq, (pages, pressure) in enumerate(((63, 0), (8, 1)), 1):
            def serve():
                for slot, server in enumerate(servers):
                    pos = (slot - start) % 3
                    count = 0 if pos == 0 else pages
                    fields = [3, WIDTH, 10 + slot, seq, (0, pressure, 2)[pos], 0, count, DOMAIN]
                    for edge in edges[:count]:
                        fields.extend(edge)
                    with poll(server, version=3) as link:
                        link.sendall(response(fields))

            choice = index.choose(tokens(path[:pages]) + [42], serve)
            assert (choice.slot, choice.cpu) == ((start + 1) % 3, pages), choice
            assert choice.donor_epoch == 0, choice


@contextmanager
def pressure(a, rid):
    with ExitStack() as streams:
        with a.gate.pause():
            pending = [streams.enter_context(reactor.generate(a.port, i, [i], 1))
                       for i in (rid, rid + 1)]
            a.gate.wait()
            assert a.snapshot()[0] == 2
            yield
        for i, stream in enumerate(pending, rid):
            check_events(stream, i, expected_tokens([i], 1))
    a.idle()


def routed(index, a, b):
    decisions = []
    for start, end in ((0, 2), (2, 4)):
        path = tuple(range(1, end + 1))
        prompt = tokens(path) + [777]
        reference = sample(a.port, end, prompt, LIMIT)
        assert reference == expected_tokens(prompt, LIMIT)
        a.idle()
        edges = {(key(path[:i]), key(path[:i + 1])) for i in range(end)}
        assert a.snapshot() == (0, edges, edges)
        local = index.choose(prompt)
        assert (local.slot, local.epoch, local.gpu, local.cpu, local.queue) == (0, a.epoch, end, 0, 0), local
        assert local[-4:] == (0, 0, 0, 0), local
        with pressure(a, 100 + end):
            choice = index.choose(prompt)
            assert (choice.slot, choice.epoch, choice.gpu, choice.cpu, choice.queue) == (
                1, b.epoch, start, 0, 0,
            ), choice
            assert choice[-4:] == (0, a.epoch, start, end), choice
            # A whole last page still needs its final token run for logits.
            assert index.choose(prompt[:-1]).end == end - 1
            with b.hinted(choice.rid, prompt, a, choice.start, choice.end,
                          epoch=choice.epoch, source=choice.donor_epoch) as stream:
                check_events(stream, choice.rid, reference)
            decisions.append(choice._asdict())
        a.idle(peer_exports=end)
        b.idle(peer_imports=end, peer_misses=0, restores=end, spills=0, hits=start * WIDTH)
        assert b.snapshot() == (0, edges, edges)
    assert request_json(b.port, "POST", "/drop_gpu") == {"dropped": True}
    assert b.snapshot() == (0, set(), edges)
    # Replay the last hint after B has acquired the whole CPU prefix.
    with b.hinted(1, prompt, a, choice.start, choice.end) as replay:
        check_events(replay, 1, reference)
    b.idle(peer_imports=end, restores=2 * end, spills=0)
    a.idle(peer_exports=end)
    return decisions


def seed(node, label):
    prompt = tokens((label,)) + [777]
    assert sample(node.port, label, prompt, LIMIT) == expected_tokens(prompt, LIMIT)
    node.idle()
    return prompt


def miss(a, b, rid, prompt, **hint):
    before = b.idle()
    exports = a.idle()["peer_exports"] if a.process.poll() is None else None
    with b.hinted(rid, prompt, a, **hint) as stream:
        check_events(stream, rid, expected_tokens(prompt, LIMIT))
    b.idle(peer_misses=before["peer_misses"] + 1, peer_imports=before["peer_imports"],
           restores=before["restores"], spills=before["spills"] + 1)
    if exports is not None:
        a.idle(peer_exports=exports)


def cancel_import(a, b, label, *, disconnect):
    prompt = seed(a, label)
    busy = seed(a, label + 1)
    before = b.idle()
    rid = 200 + label
    edge = (key(()), key((label,)))
    with b.gate.pause(imported=True), b.hinted(rid, prompt, a) as stream:
        b.gate.wait()
        wait_metrics(b.port, peer_pending=1)
        # The unrelated request must finish locally while the importer is busy.
        with b.hinted(rid + 1, busy, a) as other:
            check_events(other, rid + 1, expected_tokens(busy, LIMIT))
        if disconnect:
            stream.close()
        else:
            reactor.cancel(b.port, rid, stream)
        wait_metrics(b.port, peer_pending=1, cancelled=before["cancelled"] + 1,
                     terminals=before["terminals"] + 2, peer_misses=before["peer_misses"] + 1)
        assert request_json(b.port, "DELETE", f"/generate/{rid}", status=404) == {}
        assert edge not in b.snapshot()[2]
    b.idle(peer_imports=before["peer_imports"], terminals=before["terminals"] + 2,
           cancelled=before["cancelled"] + 1)
    _, gpu, cpu = b.snapshot()
    assert edge not in gpu | cpu
    with b.hinted(rid + 2, prompt, a) as retry:
        check_events(retry, rid + 2, expected_tokens(prompt, LIMIT))
    b.idle(peer_imports=before["peer_imports"] + 1, restores=before["restores"] + 1)


@contextmanager
def peer_nodes(host, worker, *, split=False, split_donor=False):
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(4)]
        for sock in sockets:
            sock.bind((HOST, 0))
        ports = [sock.getsockname()[1] for sock in sockets]
        a = Node(stack, host, worker, 11, 0, sockets[:2], ports[2:], split=split_donor)
        b = Node(stack, host, worker, 22, 5 if split else 3, sockets[2:], ports[:2], split=split)
        yield stack, a, b


def run(host, worker, route, *, split=False):
    with peer_nodes(host, worker, split=split, split_donor=split) as (stack, a, b):
        decisions = routed(PeerIndex(stack, route, a.port, b.port), a, b)
        # Reverse the roles. A local recompute can match the tokens but
        # cannot satisfy the donor, import and restore receipts.
        reverse = seed(b, 5)
        with a.hinted(50, reverse, b) as stream:
            check_events(stream, 50, expected_tokens(reverse, LIMIT))
        b.idle(peer_exports=1)
        a.idle(peer_imports=1, restores=1)
        # Identical last page on A, different ancestor. B already owns the ancestor.
        miss(a, b, 51, tokens((5, 2)) + [777], start=1, end=2)
        miss(a, b, 52, seed(a, 6), source=a.epoch - 1)
        miss(a, b, 53, seed(a, 7), epoch=b.epoch - 1)
        cancel_import(a, b, 8, disconnect=False)
        cancel_import(a, b, 11, disconnect=True)
        lost = seed(a, 14)
        last = seed(a, 15)
        donor = a.idle()
        a.drain()
        assert a.process.wait(timeout=TIMEOUT) == a.device.wait(timeout=TIMEOUT) == 0
        miss(a, b, 54, lost)
        receiver = b.idle()
        with ExitStack() as streams:
            with b.gate.pause(imported=False):
                stream = streams.enter_context(b.hinted(55, last, a))
                b.gate.wait()
                b.drain()
                with reactor.generate(b.port, 56, [1], 1, status=503):
                    pass
                wait_metrics(b.port, peer_pending=1)
            check_events(stream, 55, expected_tokens(last, LIMIT))
    return dict(decisions=decisions, donor=donor, receiver_before_drain=receiver)


def wait_for_peer_polls(port):
    # The second frontend poll starts after the first has reconciled this view.
    before = request_json(port, "GET", "/routing/v3")[3]
    deadline = monotonic() + TIMEOUT
    attempts = 0
    while True:
        sleep(0.05)
        attempts += 1
        seq = request_json(port, "GET", "/routing/v3")[3]
        polls = seq - before - attempts
        if polls >= 2:
            return
        assert monotonic() < deadline, (port, polls)


def native(host, worker, route, frontend, *, split=False):
    with peer_nodes(host, worker, split=split) as (_, a, b), TemporaryDirectory() as assets:
        fixture(Path(assets))
        with socket.socket() as reserved:
            reserved.bind((HOST, 0))
            client = reserved.getsockname()[1]
        prompt = list(b"peer cache over HTTP with donor ?")
        pages = (len(prompt) - 1) // WIDTH
        reference = sample(a.port, 1, prompt, LIMIT)
        assert reference == expected_tokens(prompt, LIMIT)
        a.idle()
        b.idle(terminals=0, peer_imports=0, peer_misses=0)
        with process(frontend, f"{a.port},{b.port}", str(client), "mock", assets,
                     route, "42", "--peer") as proc:
            with pressure(a, 100):
                wait_for_peer_polls(a.port)
                wait_for_peer_polls(b.port)
                assert request_json(client, "GET", "/ready") == {"status": "ready"}
                with b.gate.pause(imported=True):
                    # Disconnect before the host sees the worker's successful receipt.
                    with start_client(client, prompt=prompt, max_tokens=LIMIT, stream=True):
                        b.gate.wait()
                        wait_metrics(b.port, peer_pending=1, terminals=0)
                    cancelled = wait_metrics(b.port, active=1, inflight=1, peer_pending=1,
                                             peer_imports=0, cancelled=1, terminals=1)
                    assert cancelled["committed"] > 0, cancelled
                    assert b.snapshot()[1:] == (set(), set())
                b.idle(peer_imports=0, restores=0, cancelled=1, terminals=1)
                assert b.snapshot() == (0, set(), set())
                wait_for_peer_polls(b.port)
                with (start_client(client, prompt=prompt, max_tokens=LIMIT, stream=True) as conn,
                      conn.getresponse() as response):
                    assert response.status == 200, response.status
                    choices = [reactor.read_event(response)["choices"][0] for _ in reference]
                    text = "".join(choice["text"] for choice in choices)
                    assert text == bytes(reference).decode("ascii"), choices
                    assert reactor.read_event(response)["choices"][0]["finish_reason"] == "length"
                    assert reactor.read_event(response) is None and not response.read(1)
                receiver = b.idle(peer_imports=pages, restores=pages, spills=0, peer_misses=0,
                                  cancelled=1, terminals=2)
                assert proc.poll() is None
            donor = a.idle(peer_exports=pages + 1, terminals=3)
            assert b.snapshot() == a.snapshot()
        a.drain()
        b.drain()
    return dict(tokens=reference, text=text, donor=donor, receiver=receiver, cancelled=cancelled)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "worker", "route"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--frontend", type=Path, help="also test rattle-dynamo --peer over HTTP")
    args = parser.parse_args()
    host, worker, route = args.host.resolve(), args.worker.resolve(), args.route.resolve()
    prefer_local(route)
    report = run(host, worker, route)
    report["split"] = run(host, worker, route, split=True)
    if args.frontend:
        report["frontend"] = native(host, worker, route, args.frontend.resolve())
        report["split_frontend"] = native(host, worker, route, args.frontend.resolve(), split=True)
    print(json.dumps(report, sort_keys=True))
