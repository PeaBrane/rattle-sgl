"""Black-box checks for per-frontend CRTC snapshot publication and prefix scoring."""

import argparse
from contextlib import ExitStack, contextmanager
import json
import random
from time import monotonic, sleep

from protocols.route.index import Index as ReplayIndex
from tests.local_index import Index
from tests.reactor import TIMEOUT, accept_lane, listener
from tests.tier_reactor import WIDTH


ROOT = 0xCBF29CE484222325
U64 = (1 << 64) - 1


def tokens(path):
    return [token for label in path for token in (65536 + label, *range(1, WIDTH))]


def key(path):
    value = ROOT
    for token in tokens(path):
        value = ((value ^ token) * 0x100000001B3) & U64
    return value


def frame(seq, gpu=(), cpu=(), *, epoch=8, queue=0, domain=None):
    fields = [2 if domain is None else 3, WIDTH, epoch, seq, queue, len(gpu), len(cpu)]
    if domain is not None:
        fields.append(domain)
    for parent, child in (*gpu, *cpu):
        fields.extend((parent, child))
    return fields


def response(fields):
    body = json.dumps(fields, separators=(",", ":")).encode()
    return f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body


@contextmanager
def poll(server, version=2):
    with ExitStack() as stack:
        link, reader = accept_lane(stack, server)
        assert reader.readline(256) == f"GET /routing/v{version} HTTP/1.1\r\n".encode()
        for _ in range(32):
            if reader.readline(1024) == b"\r\n":
                break
        else:
            raise AssertionError("missing end of request headers")
        yield link


class CRTC(Index):
    def __init__(self, stack, binary, instance, workers=1, interval=0, *, version=2):
        self.version = version
        self.servers = [listener(stack) for _ in range(workers)]
        ports = [s.getsockname()[1] for s in self.servers]
        mode = "--peer" if version == 3 else "--crtc"
        super().__init__(stack, binary, instance, ports, interval, mode=mode)

    def refresh(self, *frames):
        def serve():
            for server, fields in zip(self.servers, frames, strict=True):
                with poll(server, version=self.version) as link:
                    link.sendall(fields if isinstance(fields, bytes) else response(fields))

        self.sync(serve)

    def stats(self):
        print("stats", file=self.proc.stdin, flush=True)
        return tuple(map(int, self.receive().split()))

    def read(self, prompt):
        fields = self.lookup(prompt)
        return (fields[0], *fields[2:]) if fields is not None else None


def forks(binary):
    rng = random.Random(0xC47C)
    paths = [(1, 2, 3, 4, 5, 6), (2, 2, 3, 4, 5, 6)]
    for label in range(10, 22):
        base = rng.choice(paths)
        paths.append(base[:rng.randrange(1, len(base))] + (label, 7, 8))
    with ExitStack() as stack:
        index = CRTC(stack, binary, 41, workers=2)
        flat = stack.enter_context(ReplayIndex(binary, 2))
        for seq in range(1, 65):
            views, frames = [], []
            for slot in range(2):
                # Randomly truncate branches and move the GPU/CPU boundary.
                tiers = {}
                for path in rng.sample(paths, 8):
                    for depth in range(1, rng.randrange(len(path) + 1) + 1):
                        node = path[:depth]
                        if node not in tiers:
                            tiers[node] = tiers.get(node[:-1], True) and rng.random() < 0.8
                gpu, cpu = [], []
                for node, device in tiers.items():
                    (gpu if device else cpu).append((key(node[:-1]), key(node)))
                rng.shuffle(gpu)
                rng.shuffle(cpu)
                queue = rng.randrange(3)
                views.append((tiers, queue))
                frames.append(frame(seq, gpu, cpu, epoch=slot + 1, queue=queue))
                # The replay oracle receives rooted page IDs without parent
                # pairs. Compare only complete, fresh snapshots on both sides.
                assert flat.snapshot(slot, slot + 1, seq, queue,
                                     [k for _, k in gpu], [k for _, k in cpu]) == "applied"
            index.refresh(*frames)
            for path in paths:
                prompt = tokens(path) + [42] * rng.randrange(2)
                eligible = path[:(len(prompt) - 1) // WIDTH]
                sticky = key(path[:1]) % 2
                ranked = []
                for slot, (tiers, queue) in enumerate(views):
                    # Score the original token paths without using any wire edges.
                    hits = [tiers[eligible[:i]] for i in range(1, len(eligible) + 1)
                            if eligible[:i] in tiers]
                    gpu, cpu = sum(hits), len(hits) - sum(hits)
                    row = (slot, slot + 1, seq, gpu, cpu, queue)
                    ranked.append((4 * queue - 2 * gpu - cpu, slot != sticky, row))
                expected = min(ranked)[2]
                actual = index.read(prompt)
                keys = [key(eligible[:i]) for i in range(1, len(eligible) + 1)]
                hit = flat.choose(sticky, keys)
                baseline = (hit.worker, hit.epoch, hit.seq, hit.gpu, hit.cpu, hit.queue)
                assert hit.ready and actual == expected == baseline, (
                    path, eligible, expected, actual, baseline,
                )


def replay(binary):
    a, b, c = (key((1, 2, 3)[:n]) for n in (1, 2, 3))
    prompt = tokens((1, 2, 3)) + [42]
    with ExitStack() as stack:
        index = CRTC(stack, binary, 42)

        def check(fields, expected):
            index.refresh(fields)
            actual = index.read(prompt)
            assert actual == expected, (fields[:16], expected, actual)

        assert index.read(prompt) is None
        good = frame(7, [(ROOT, a), (b, c)], [(a, b)], queue=1)
        check(good, (0, 8, 7, 1, 1, 1))  # No GPU credit beyond the first CPU edge.
        check(frame(7), (0, 8, 7, 1, 1, 1))
        check(frame(6), None)
        check(good, None)
        check(frame(9, [(b, c)], [(a, b)]), (0, 8, 9, 0, 0, 0))  # CPU orphan
        check(frame(10, [(ROOT, a), (ROOT, b), (b, c)]), (0, 8, 10, 1, 0, 0))
        # Reintroducing the right parent without its child must not revive the old tail.
        check(frame(11, [(ROOT, a), (a, b)]), (0, 8, 11, 2, 0, 0))
        check(frame(1, epoch=9), (0, 9, 1, 0, 0, 0))
        check(frame(U64, [(ROOT, a)]), None)
        check(frame(1, epoch=9), None)

        # An invalid high epoch must not poison the recovery watermark.
        for malformed in (b"+99", b"099"):
            check(response(frame(1, epoch=999)).replace(b"999", malformed), None)
        check(frame(2, epoch=9), (0, 9, 2, 0, 0, 0))

        edge = (ROOT, a)
        invalid = [
            response(frame(3, epoch=9))[:-1],
            b"", b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\n\r\n",
            [1, WIDTH, 9, 3, 0, 0, 0], [2, 32, 9, 3, 0, 0, 0],
            [2, WIDTH, 9, 3, 0, 1, 0, ROOT], [2, WIDTH, 9, 3, 0, 0, 0, ROOT, a],
            frame(3, [edge, edge]), frame(3, [edge], [edge]), frame(3, queue=129),
            frame(3, [(ROOT, ROOT)]), frame(3, [(a, b)]),
            frame(3, [edge], [(b, c), (c, b)]), frame(3, [(a, a)]),
            frame(3, [(ROOT, U64 + 1)]),
        ]
        for offset, bad in enumerate(invalid):
            epoch = 10 + offset
            valid = frame(2, [edge], epoch=epoch)
            check(valid, (0, epoch, 2, 1, 0, 0))
            if isinstance(bad, list):
                bad[2] = epoch
            check(bad, None)
            check(valid, None)  # A duplicate cannot restore eligibility after a failed poll.


def full_snapshot(binary, version):
    # Match a 64-page path, with one token reserved for logits. Unrelated
    # 20-digit keys fill both tiers and exercise the expanded HTTP frame bound.
    path = tuple(range(1, 65))
    prompt = tokens(path)
    chain = [(key(path[:i]), key(path[:i + 1])) for i in range(len(path))]
    leaves = [(ROOT, U64 - i) for i in range(1216)]
    gpu = chain[:32] + leaves[:224]
    cpu = chain[32:] + leaves[224:]
    extra = (ROOT, U64 - len(leaves))
    domain = U64 if version == 3 else None
    missing = (b"", b"") if domain is not None else ()
    no_donor = (0, 0, 0, 0) if domain is not None else ()

    with ExitStack() as stack:
        index = CRTC(stack, binary, 46, workers=1 + len(missing), version=version)

        def local(seq, device, host):
            return frame(seq, device, host, epoch=U64, domain=domain)

        maximum = response(local(1, gpu[::-1], cpu[::-1]))
        assert len(maximum) > 33 * 1024
        index.refresh(maximum, *missing)
        assert index.read(prompt) == (0, U64, 1, 32, 31, 0, *no_donor)

        index.refresh(local(2, gpu, [*cpu, extra]), *missing)
        assert index.read(prompt) is None
        index.refresh(local(3, [*gpu, extra], cpu), *missing)
        assert index.read(prompt) is None
        index.refresh(local(4, gpu, cpu), *missing)
        assert index.read(prompt) == (0, U64, 4, 32, 31, 0, *no_donor)

        if version == 3:
            # The destination stops at page 34. The first donor fills two
            # pages before its own gap. A second donor cannot extend that range.
            local_cpu = [*cpu[:2], extra, *cpu[3:]]
            index.refresh(
                local(5, gpu, local_cpu),
                frame(1, cpu=chain[34:36] + chain[37:38], epoch=9, queue=2, domain=domain),
                frame(1, cpu=chain[36:37], epoch=10, queue=2, domain=domain),
            )
            assert index.read(prompt) == (0, U64, 5, 32, 2, 0, 1, 9, 34, 36)


def retire(binary):
    # Prefix truncation, re-merging and stale cleanup on the highest slot.
    path = (4, 9, 2, 7)
    stem = [(key(path[:i]), key(path[:i + 1])) for i in range(len(path))]
    sibling = (key(path[:2]), key((4, 9, 6)))
    prompt = tokens(path) + [42]
    with ExitStack() as stack:
        index = CRTC(stack, binary, 44, workers=32)
        others = [frame(1, stem[:2] + [sibling], queue=4) for _ in range(31)]
        index.refresh(*others, frame(1, stem[:2], stem[2:]))
        assert index.read(prompt) == (31, 8, 1, 2, 2, 0)
        assert index.stats() == (3, 5, 64)
        index.refresh(*others, b"")
        assert index.stats() == (3, 5, 64)
        stale = index.read(prompt)
        assert stale[0] != 31 and stale[3:5] == (2, 0)
        index.refresh(*others, b"")
        assert index.stats() == (1, 3, 31)  # unique suffix removed, shared stem re-merged
        index.refresh(*others, frame(2, stem))
        assert index.read(prompt) == (31, 8, 2, 4, 0, 0)
        assert index.read(tokens((4, 9, 6)) + [42])[3:5] == (2, 0)

    with ExitStack() as stack:
        index = CRTC(stack, binary, 45)
        index.refresh(frame(1, stem))
        index.refresh(b"")
        # Rebind the exact same topology before the pending trim runs.
        index.refresh(frame(2, stem))
        assert index.read(prompt) == (0, 8, 2, 4, 0, 0)
        sleep(3.05)
        index.refresh(frame(2, stem))
        assert index.read(prompt) is None
        index.refresh(frame(3, stem[:1]))
        assert index.read(prompt) == (0, 8, 3, 1, 0, 0)


def publication(binary):
    path = (1, 2, 3, 4)
    edges = [(key(path[:i]), key(path[:i + 1])) for i in range(len(path))]
    prompt = tokens(path) + [42]
    with ExitStack() as stack:
        index = CRTC(stack, binary, 43, interval=50)
        old = None
        for seq in range(1, 9):
            if seq % 2:
                fields = frame(seq, edges, queue=7)
                new = (0, 8, seq, 4, 0, 7)
            else:
                fields = frame(seq, cpu=edges[:2], queue=1)
                new = (0, 8, seq, 0, 2, 1)
            with poll(index.servers[0]) as link:
                data = response(fields)
                link.sendall(data[:-1])
                # Fetch in flight, last coherent view still usable.
                assert index.read(prompt) == old
                link.sendall(data[-1:])
            deadline = monotonic() + TIMEOUT
            while True:
                actual = index.read(prompt)
                if actual == new:
                    break
                assert actual == old and monotonic() < deadline, (old, new, actual)
                sleep(0.001)
            old = new


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route")
    args = parser.parse_args()
    forks(args.route)
    replay(args.route)
    full_snapshot(args.route, 2)
    full_snapshot(args.route, 3)
    retire(args.route)
    publication(args.route)
    print("CRTC route checks passed (896 oracle choices, replay, full snapshots, peer gaps, concurrent reads)")
