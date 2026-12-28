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
    def __init__(self, stack, host, worker, epoch, lane, local, remote, *, split=False, watch=()):
        self.epoch = epoch
        self.split = split
        self.port, data = (sock.getsockname()[1] for sock in local)
        other, peer = remote
        flags = []
        if split:
            decoder = stack.enter_context(child(worker, "--mode", "decode", "--model", "mock"))
            decode, transfer, spill, restore = device_ports(decoder, 4)
            flags = ["--decode-port", str(transfer)]
        local[1].close()
        self.device = stack.enter_context(child(
            worker, "--mode", "prefill" if split else "peer", "--model", "mock", *flags,
            "--peer-listen", f"{HOST}:{data}",
            "--peer", f"{other}={HOST}:{peer}",
        ))
        ports = device_ports(self.device, 7 if split else 5)
        if split:
            ports.extend((decode, spill, restore))
        self.gate = stack.enter_context(watch_reply(ports, lane))
        self.watched = [stack.enter_context(watch_reply(ports, i)) for i in watch]
        local[0].close()
        self.process = stack.enter_context(child(
            host, "--serve-split-peer" if split else "--serve-peer", str(self.port),
            *map(str, ports), "--route-epoch", str(epoch),
            "--peer-domain", str(DOMAIN), "--kv-events",
        ))
        assert reactor.listen_port(self.process.stdout) == self.port

    def idle(self, **expected):
        if self.split:
            expected["decode_dma"] = 0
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
def peer_nodes(host, worker, *, split=False, split_donor=False, watch=()):
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(4)]
        for sock in sockets:
            sock.bind((HOST, 0))
        ports = [sock.getsockname()[1] for sock in sockets]
        a = Node(stack, host, worker, 11, 0, sockets[:2], ports[2:], split=split_donor)
        b = Node(stack, host, worker, 22, 5 if split else 3, sockets[2:], ports[:2],
                 split=split, watch=watch)
        yield stack, a, b


def split_tiers(host, worker):
    with peer_nodes(host, worker, split=True, watch=(3, 8, 9)) as (_, a, b):
        p_spill, d_spill, d_restore = b.watched
        # D completes the first page with a generated token. Only P completes
        # a full page for the unrelated prompt, even though D receives a copy.
        prompt = tokens((17,))[:-1]
        output = expected_tokens(prompt, LIMIT)
        prefix = prompt + output[:1]
        fork = prefix + [888]
        answer = expected_tokens(fork, LIMIT)
        other = tokens((18,)) + [777]
        reference = expected_tokens(other, LIMIT)
        with p_spill.pause():
            with d_spill.pause():
                with reactor.generate(b.port, 1, prompt, LIMIT) as stream:
                    d_spill.wait()
                    check_events(stream, 1, output)
                detached = wait_metrics(b.port, active=0, waiting=0, inflight=1, pinned=1,
                                        committed=1, dma=0, decode_dma=1, terminals=1,
                                        spills=0, decode_spills=0, decode_cpu_cached=0)
                assert request_json(b.port, "POST", "/drop_gpu", status=409) == {}
                reactor.check_prefix_cache(b.port, prefix)

                # A second reader can retire without releasing the writer's lease.
                assert sample(b.port, 2, fork, LIMIT) == answer
                wait_metrics(b.port, active=0, inflight=1, pinned=1, committed=1,
                             decode_dma=1, hits=WIDTH, local_prefills=1, terminals=2)
                with reactor.generate(b.port, 3, other, LIMIT) as stream:
                    p_spill.wait()
                    check_events(stream, 3, reference)
                both = wait_metrics(b.port, active=0, inflight=2, pinned=2, committed=2,
                                    dma=1, decode_dma=1, cpu_cached=0, decode_cpu_cached=0,
                                    spills=0, decode_spills=0, terminals=3)
                assert not b.snapshot()[2]
            wait_metrics(b.port, active=0, inflight=1, pinned=1, committed=1,
                         dma=1, decode_dma=0, spills=0, decode_spills=1)
            assert request_json(b.port, "POST", "/drop_gpu", status=409) == {}
        saved = b.idle(spills=1, decode_spills=1, cpu_cached=1, decode_cpu_cached=1)
        _, gpu, host_pages = b.snapshot()
        assert len(host_pages) == 2 and host_pages == gpu and (key(()), key((18,))) in host_pages
        assert request_json(b.port, "POST", "/drop_gpu") == {"dropped": True}

        with d_restore.pause(), reactor.generate(b.port, 4, fork, LIMIT) as stream:
            d_restore.wait()
            reactor.cancel(b.port, 4, stream)
            stopped = wait_metrics(b.port, active=1, inflight=1, pinned=1, committed=2,
                                   dma=0, decode_dma=1, decode_restores=0,
                                   terminals=4, cancelled=1)
            assert request_json(b.port, "POST", "/drop_gpu", status=409) == {}
            reactor.check_prefix_cache(b.port, [])
        b.idle(terminals=4, cancelled=1, decode_restores=0, decode_cpu_cached=1)
        reactor.check_prefix_cache(b.port, [])
        with reactor.generate(b.port, 4, fork, LIMIT, status=409):
            pass

        # Overwrite the cancelled restore's slot. After P restores a page,
        # even its one-token suffix must stay on P and cross to D.
        assert sample(b.port, 5, other, LIMIT) == reference
        mirrored = len(prompt) + 2 * len(other)
        b.idle(restores=1, decode_restores=0, pd_tokens=mirrored, local_prefills=1)
        assert request_json(b.port, "POST", "/drop_gpu") == {"dropped": True}
        # Even a valid donor hint must yield to a local D restore.
        assert sample(a.port, 1, fork, LIMIT) == answer
        a.idle(spills=1)
        with b.hinted(6, fork, a) as stream:
            check_events(stream, 6, answer)
        recovered = b.idle(terminals=6, cancelled=1, stale=0, restores=1, decode_restores=1,
                           spills=1, decode_spills=1, hits=WIDTH, local_prefills=2,
                           pd_tokens=mirrored, dp_pages=0, peer_imports=0, peer_misses=0)
        a.idle(peer_exports=0)
        reactor.check_prefix_cache(b.port, prefix)

        # A pending peer import vetoes the same short local append. The
        # restored page exists only on D, so P must pull it before use.
        busy = seed(a, 19)
        with b.gate.pause(imported=True), b.hinted(7, busy, a) as stream:
            b.gate.wait()
            assert sample(b.port, 8, fork, LIMIT) == answer
            busy_stats = wait_metrics(b.port, peer_pending=1, hits=2 * WIDTH, dp_pages=1,
                                      pd_tokens=mirrored + 1, local_prefills=2)
            reactor.cancel(b.port, 7, stream)
        b.idle(terminals=8, cancelled=2, stale=0, peer_imports=0)
        a.drain()
        b.drain()
    return dict(detached=detached, both=both, saved=saved, stopped=stopped, recovered=recovered,
                pressure=busy_stats)


def spill_pressure(host, worker):
    """Each request completes ten more P pages behind an eight-spill limit."""
    with peer_nodes(host, worker, split=True, watch=(3,)) as (_, a, b):
        spill, = b.watched

        def extend(rid, pages):
            prefix = tokens(range(1, pages + 1))
            prompt = prefix + [777]
            with reactor.generate(b.port, rid, prompt, LIMIT) as stream:
                spill.wait()
                check_events(stream, rid, expected_tokens(prompt, LIMIT))
            reactor.check_prefix_cache(b.port, prefix)
            assert request_json(b.port, "POST", "/drop_gpu", status=409) == {}

        with spill.pause():
            extend(1, 10)
            held = wait_metrics(b.port, active=0, waiting=0, terminals=1, inflight=8,
                                pinned=8, committed=8, dma=8, decode_dma=0,
                                spills=0, cpu_cached=0, spill_skips=2)
        saved = b.idle(terminals=1, spills=8, cpu_cached=8, spill_skips=2, stale=0)

        # All ten GPU ancestors, including the two skipped CPU images, must
        # stay pinned alongside the eight new pages until their receipts.
        with spill.pause():
            extend(2, 20)
            b.drain()
            with reactor.generate(b.port, 3, [1], 1, status=503):
                pass
            draining = wait_metrics(b.port, active=0, waiting=0, terminals=2, hits=10 * WIDTH,
                                    inflight=8, pinned=18, committed=18, dma=8, decode_dma=0,
                                    spills=8, cpu_cached=8, spill_skips=4, stale=0)
            assert b.process.poll() is None
        assert b.process.wait(timeout=TIMEOUT) == 0
        a.drain()
    return dict(held=held, saved=saved, draining=draining)


def different_decode(host, worker):
    """D1 contributes a generated page to the P2/D2 pair, without a return pin."""
    with peer_nodes(host, worker, split=True, split_donor=True) as (_, a, b):
        prompt = tokens((20, 21))[:-1]
        generated = expected_tokens(prompt, LIMIT)
        assert sample(a.port, 1, prompt, LIMIT) == generated
        a.idle(spills=1, decode_spills=1)
        assert request_json(a.port, "POST", "/drop_gpu") == {"dropped": True}
        _, gpu, images = a.snapshot()
        assert not gpu and len(images) == 2
        # The receiver already owns A. Ask for B, which exists solely on D1's host.
        seed = prompt[:WIDTH] + [777]
        assert sample(b.port, 1, seed, LIMIT) == expected_tokens(seed, LIMIT)
        b.idle(spills=1)
        suffix = [800 + i for i in range(WIDTH + 1)]
        continuation = prompt + generated[:1] + suffix
        with b.hinted(2, continuation, a, start=1, end=2) as stream:
            check_events(stream, 2, expected_tokens(continuation, LIMIT))
        donor = a.idle(peer_exports=1, decode_restores=0, stale=0)
        receiver = b.idle(hits=WIDTH, restores=1, peer_imports=1, peer_misses=0,
                          pd_tokens=len(seed) + WIDTH + len(suffix), stale=0)
        assert not a.snapshot()[1]
        a.drain()
        b.drain()
    return dict(donor=donor, receiver=receiver)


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
    report["split_tiers"] = split_tiers(host, worker)
    report["spill_pressure"] = spill_pressure(host, worker)
    report["different_decode"] = different_decode(host, worker)
    if args.frontend:
        report["frontend"] = native(host, worker, route, args.frontend.resolve())
        report["split_frontend"] = native(host, worker, route, args.frontend.resolve(), split=True)
    print(json.dumps(report, sort_keys=True))
