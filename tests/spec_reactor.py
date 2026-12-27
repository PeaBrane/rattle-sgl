"""Deterministic speculative device faults plus a real loopback worker run."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
from unittest.mock import patch

from serving import spec_device
from serving.compute_worker import CONFIG, COUNT, ProtocolError, _read_batch, _read_exact
from serving.driver import Mock, Row
from serving.spec_device import GRANT, MAGIC, REPLY, Worker
from tests import reactor as http
from tests.reactor_worker import child, reference, sample


class Device:
    """Hold a real mock worker's replies, observing physical KV before each ack."""

    def __init__(self, link, stream):
        self.link, self.stream = link, stream
        assert CONFIG.unpack(self.read(CONFIG)) == (MAGIC, 256, 16, 8)
        self.model = Mock(256, 16)
        self.worker = Worker(self.model, lambda: None)
        link.sendall(b"SPC1")

    def read(self, layout):
        return _read_exact(self.stream, layout.size)

    def batch(self):
        count, = COUNT.unpack(self.read(COUNT))
        assert 1 <= count <= 8
        widths = struct.unpack(f"<{count}I", _read_exact(self.stream, count * 4))
        rows = _read_batch(self.stream, count, 256, 16)
        replies = REPLY.iter_unpack(self.worker.forward(rows, widths))
        return {row.rid: (row, n, reply) for row, n, reply in zip(rows, widths, replies, strict=True)}

    def grant(self, row, start):
        assert COUNT.unpack(self.read(COUNT)) == (0,)
        rid, ticket, grant, clear, end = GRANT.unpack(self.read(GRANT))
        assert (rid, ticket, clear, end) == (row.rid, row.ticket, start, row.start + len(row.tokens))
        assert grant > ticket
        reply = self.worker.grant(rid, ticket, grant, clear, end)
        for pos in range(start, end):
            assert self.model.kv[row.pages[pos // 16]][pos % 16] == 0
        return reply

    def send(self, *frames):
        self.link.sendall(b"".join(frames))


def check_events(stream, rid, tokens, reason="length"):
    for t in tokens:
        assert http.read_event(stream) == {"id": rid, "token": t}
    http.finish(stream, rid, reason)


def worker_fences():
    model = Mock(4, 16)
    sync = []
    worker = Worker(model, lambda: sync.append(True))
    row = Row(10, 1, 0, [3], [7, 8, 9, 10])
    worker.forward([row], (2,))
    assert len(sync) == 1 and all(model.kv[3][:4])

    def refuse(operation, *args):
        before = [page.copy() for page in model.kv]
        try:
            operation(*args)
        except ProtocolError:
            assert model.kv == before
            return
        raise AssertionError("unsafe worker operation accepted")

    refuse(worker.forward, [Row(11, 2, 0, [3], [1])], (0,))
    refuse(worker.grant, 10, 1, 1, 2, 4)
    refuse(worker.grant, 11, 1, 2, 2, 4)
    refuse(worker.grant, 10, 1, 2, 1, 4)
    refuse(worker.grant, 10, 1, 2, 3, 5)
    worker.grant(10, 1, 2, 3, 4)
    assert len(sync) == 2 and all(model.kv[3][:3]) and model.kv[3][3] == 0
    refuse(worker.grant, 10, 1, 3, 2, 4)
    worker.grant(10, 1, 3, 0, 4)
    assert len(sync) == 3 and not any(model.kv[3])
    worker.forward([Row(11, 4, 0, [3], [1])], (0,))
    refuse(worker.grant, 10, 1, 5, 0, 4)


@contextmanager
def fixture(binary):
    with socket.socket() as listener, ExitStack() as stack:
        listener.bind((http.HOST, 0))
        listener.listen(1)
        listener.settimeout(http.TIMEOUT)
        proc = stack.enter_context(child(
            binary, "--serve-spec", "0", str(listener.getsockname()[1]), "--kv-events",
        ))
        link = stack.enter_context(listener.accept()[0])
        link.settimeout(http.TIMEOUT)
        device = Device(link, stack.enter_context(link.makefile("rb")))
        yield http.listen_port(proc.stdout), device
        assert proc.wait(timeout=http.TIMEOUT) == 0


def faults(binary):
    base = list(range(1000, 1016))
    prompts = {
        rid: base + (list(range(100 * rid, 100 * rid + 5)) * 3)[:14]
        for rid in range(2, 10)
    }
    with fixture(binary) as (port, d), ExitStack() as stack:
        # Warm one immutable shared page. Hold the ordinary row until all
        # eight clients are waiting, so the next batch is deterministic.
        with http.generate(port, 1, base + [70], 1) as first:
            _, width, barrier = d.batch()[1]
            assert width == 0
            streams = {
                rid: stack.enter_context(http.generate(port, rid, p, 1 if rid == 9 else 5))
                for rid, p in prompts.items()
            }
            http.wait_metrics(port, waiting=8, inflight=1)
            d.send(REPLY.pack(*barrier))
            check_events(first, 1, http.expected_tokens(base + [70], 1))
        batch = d.batch()
        assert set(batch) == set(prompts)
        prefix = [row.pages[0] for row, _, _ in batch.values()]
        assert len(set(prefix)) == 1
        for rid, (row, width, _) in batch.items():
            assert row.start == 16 and width == (0 if rid == 9 else 4)
        before = http.wait_metrics(port, active=8, max_batch=8, inflight=8, pinned=16, committed=16)
        assert http.request_json(port, "GET", "/cache") == [[0, base]]

        # A wrong launch, short prediction, or foreign ID must not even
        # authorize cleanup. Include an already completed ordinary request.
        a, _, reply = batch[2]
        b = batch[3][0]
        d.send(REPLY.pack(*barrier), REPLY.pack(3, *reply[1:]),
               REPLY.pack(2, b.ticket, *reply[2:4], 151936, *reply[5:]),
               REPLY.pack(2, a.ticket, 0, 4, *reply[4:]),
               REPLY.pack(2, a.ticket, 0, 5, 151936, *reply[5:]))
        assert http.wait_metrics(port, stale=5) == {**before, "stale": 5}

        # Script the predictions only. The model has populated real mock
        # pages for every pending and proposed token in the packed batch.
        def verify(rid, accepted, last):
            row, n, _ = batch[rid]
            target = row.tokens[-n:][:accepted] + [last] + [42] * (n - accepted)
            assert len(target) == 5
            d.send(REPLY.pack(rid, row.ticket, 0, len(target), *target))
            return target[:accepted]

        verify(2, 4, 52)
        narrow = d.grant(a, 34)
        assert http.request_json(port, "DELETE", "/generate/2")["cancelled"]
        check_events(streams[2], 2, [], "cancelled")
        http.request_json(port, "DELETE", "/generate/2", status=404)
        with http.generate(port, 2, [42], 1, status=409):
            pass
        streams[3].close()
        http.wait_metrics(port, cancelled=2, pinned=16, inflight=8)
        d.send(REPLY.pack(*batch[3][2]))
        early = d.grant(b, 16)
        d.send(narrow)
        wide = d.grant(a, 16)
        assert REPLY.unpack(wide)[2] > REPLY.unpack(narrow)[2]
        held = http.wait_metrics(port, spec_rescrubs=1, pinned=16, inflight=8)
        assert http.request_json(port, "GET", "/cache") == [[0, base]]

        # Even a complete-looking scrub has no authority if the grant,
        # quiescence, ID, launch or extent differs. Verify pin conservation.
        rid, ticket, grant, _, start, end, *_ = REPLY.unpack(wide)
        bad = [
            (3, ticket, grant, 1, start, end), (rid, b.ticket, grant, 1, start, end),
            (rid, ticket, grant + 1, 1, start, end), (rid, ticket, grant, 0, start, end),
            (rid, ticket, grant, 1, start + 1, end), (rid, ticket, grant, 1, start, end - 1),
        ]
        d.send(narrow, REPLY.pack(*reply), *(REPLY.pack(*fields, 0, 0, 0) for fields in bad))
        assert http.wait_metrics(port, stale=13) == {**held, "stale": 13}
        d.send(early, early, wide, wide)
        http.wait_metrics(port, stale=15, active=6, pinned=12, committed=12)
        assert http.request_json(port, "GET", "/cache") == [[0, base]]

        # A mixed packed batch can finish out of order. Accepted drafts
        # precede EOS, rejected IDs and logits after the mismatch stay hidden.
        partial = verify(4, 2, 151645)
        partial_ack = d.grant(batch[4][0], 32)
        full = verify(5, 4, 53)
        full_ack = d.grant(batch[5][0], 34)
        assert http.request_json(port, "GET", "/cache") == [[0, base]]
        d.send(full_ack, partial_ack)
        check_events(streams[5], 5, full + [53])
        check_events(streams[4], 4, partial, "stop")
        d.send(REPLY.pack(*batch[9][2]))
        check_events(streams[9], 9, http.expected_tokens(prompts[9], 1))
        for rid in (7, 6):
            verify(rid, 0, 151643)
            d.send(d.grant(batch[rid][0], 30))
            check_events(streams[rid], rid, [], "stop")

        # A correction returns the rejected tail page to reservation credit.
        # The same request's next launch must reject the previous receipt.
        verify(8, 0, 111)
        old = d.grant(batch[8][0], 30)
        d.send(old)
        assert http.read_event(streams[8]) == {"id": 8, "token": 111}
        row, n, response = d.batch()[8]
        assert row.start == 30 and row.tokens == [111] and n == 0
        held = http.wait_metrics(port, inflight=1, pinned=2, committed=3, stale=15)
        d.send(old, wide, full_ack)
        assert http.wait_metrics(port, stale=18) == {**held, "stale": 18}
        d.send(REPLY.pack(*response))
        for _ in range(3):
            _, n, response = d.batch()[8]
            if not n:
                d.send(REPLY.pack(*response))
                continue
            raise AssertionError("fixture unexpectedly proposed another draft")
        check_events(streams[8], 8, http.expected_tokens(prompts[8] + [111], 4))
        settled = http.wait_metrics(port, **http.IDLE, terminals=9, spec_accepted=6, stale=18)

        # Cross the page completed by the accepted draft. This value is
        # recomputed from the whole history independently of cached state.
        fork = prompts[4] + partial + [999]
        with http.generate(port, 10, fork, 1) as warm:
            row, n, response = d.batch()[10]
            assert row.start == 32 and n == 0
            http.request_json(port, "POST", "/drain", status=202)
            d.send(REPLY.pack(*response))
            check_events(warm, 10, http.expected_tokens(fork, 1))
    return settled


def pressure(port):
    # Exceed both the batch limit and the physical pool. Forks share
    # complete edges while separate cold writers compete for eviction.
    def check(i):
        length = (1024, 511, 129, 127)[i % 4]
        limit = (128, 33, 8, 4, 2, 1)[i % 6]
        prompt = ([3000 + i % 9, 7, 8, 9, 10] * 205)[:length]
        expected = http.expected_tokens(prompt, limit)
        assert sample(port, i + 3, prompt, limit) == expected

    with ThreadPoolExecutor(max_workers=12) as clients:
        list(clients.map(check, range(24)))
    return http.wait_metrics(port, **http.IDLE, terminals=26, stale=0, cancelled=0)


def snapshot(model, row):
    end = row.start + len(row.tokens)
    if isinstance(model, Mock):
        return [model.kv[row.pages[i // 16]][i % 16] for i in range(end)]

    import torch

    width = model.page_size
    with torch.inference_mode():
        slots = torch.tensor([row.pages[i // width] * width + i % width for i in range(end)],
                             device="cuda")
        tensors = [cache.flatten(0, 1).index_select(0, slots)
                   for layer in model.layers for cache in layer.cache]
        assert len(tensors) == 56
        return torch.stack(tensors, dim=1).cpu()


def clean(slots):
    return not any(slots) if isinstance(slots, list) else slots.count_nonzero().item() == 0


def observe_worker(control):
    def hold(**fields):
        control.sendall(json.dumps(fields).encode() + b"\n")
        assert control.recv(1) == b"+"

    class Observed(Worker):
        def forward(self, rows, widths):
            replies = super().forward(rows, widths)
            ids = [r.rid for r in rows]
            if 30 in ids:
                assert ids == [30] and widths == (0,)
                hold(stage="barrier")
            if 31 in ids:
                assert ids == [31, 32] and widths[0] > 0 and widths[1] == 0
                row, peer = rows
                assert row.start == peer.start > 0
                shared = row.start // 16
                assert row.pages[:shared] == peer.pages[:shared]
                assert set(row.pages[shared:]).isdisjoint(peer.pages)
                self.before = snapshot(self.model, row)
                assert not clean(self.before[row.start:])
                self.width = widths[0]
            return replies

        def grant(self, rid, launch, grant, clear, end):
            if rid != 31:
                return super().grant(rid, launch, grant, clear, end)
            item = self.staged[rid, launch]
            row, previous = item.row, item.cleared
            # Run the production scrub and its synchronization before
            # inspecting tensors. Withhold only the already prepared reply.
            reply = super().grant(rid, launch, grant, clear, end)
            after = snapshot(self.model, row)
            assert len(after) == end and clean(after[clear:])
            if isinstance(after, list):
                assert self.before[:clear] == after[:clear]
            else:
                assert self.before[:clear].equal(after[:clear])
            if previous is None:
                assert clear >= end - self.width > row.start
                assert not clean(after[row.start:clear])
            else:
                assert previous > clear == row.start
            hold(stage="narrow" if previous is None else "wide",
                 launch=launch, grant=grant, base=row.start, clear=clear, end=end,
                 draft=self.width, tensors=0 if isinstance(after, list) else after.shape[1])
            return reply

    control.settimeout(60)
    with patch.object(spec_device, "Worker", Observed):
        spec_device.main()


@contextmanager
def device_process(model, observed):
    if not observed:
        with child(sys.executable, "-B", "-m", "serving.spec_device", "--model", model) as worker:
            yield worker, None
        return

    parent, remote = socket.socketpair()
    with parent, remote:
        parent.settimeout(120)
        fd = remote.fileno()
        proc = subprocess.Popen(
            [sys.executable, "-B", "-m", "tests.spec_reactor", "--observe-worker", str(fd),
             "--model", model],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, bufsize=0, pass_fds=(fd,),
        )
        remote.close()
        try:
            with parent.makefile("rwb") as control:
                yield proc, control
            assert proc.wait(timeout=10) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            proc.stdout.close()


def late_stop(port, prompt, expected, control):
    def stage(name):
        report = json.loads(control.readline(1024))
        assert report["stage"] == name, report
        return report

    def resume():
        control.write(b"+")
        control.flush()

    base = (len(prompt) - 1) // 16 * 16
    trial = prompt[:base] + prompt[-15:]
    with http.generate(port, 30, prompt, 1) as barrier:
        stage("barrier")
        with (http.generate(port, 31, trial, 12) as stopped,
              http.generate(port, 32, prompt, 1) as peer):
            http.wait_metrics(port, active=1, waiting=2, inflight=1)
            resume()
            check_events(barrier, 30, expected[:1])
            narrow = stage("narrow")
            assert narrow["base"] == base and narrow["end"] >= base + 16
            check_events(peer, 32, expected[:1])
            held = http.wait_metrics(port, active=1, inflight=1, terminals=4)
            assert held["pinned"] == (narrow["end"] + 15) // 16
            cache = http.request_json(port, "GET", "/cache")
            assert http.request_json(port, "DELETE", "/generate/31")["cancelled"]
            check_events(stopped, 31, [], "cancelled")
            pins = dict(active=1, inflight=1, terminals=5, cancelled=1,
                        pinned=held["pinned"], committed=held["committed"])
            http.wait_metrics(port, **pins, spec_rescrubs=0)
            resume()
            wide = stage("wide")
            assert wide["launch"] == narrow["launch"] and wide["grant"] > narrow["grant"]
            assert wide["clear"] == base < narrow["clear"] and wide["end"] == narrow["end"]
            http.wait_metrics(port, **pins, spec_rescrubs=1)
            resume()
    drained = http.wait_metrics(port, **http.IDLE, terminals=5, cancelled=1, stale=0)
    assert http.request_json(port, "GET", "/cache") == cache
    recovery = sample(port, 33, prompt, len(expected))
    assert recovery == expected
    final = http.wait_metrics(port, **http.IDLE, terminals=6, cancelled=1, stale=0)
    assert final["hits"] - drained["hits"] == base
    return dict(narrow=narrow, wide=wide, recovery=recovery, final=final)


def exercise_worker(binary, model, *, observe_mock=False):
    http.TIMEOUT = 500
    prompt, oracle = reference(model)
    if model == "mock":
        prompt = ([17, 23, 31, 41, 47] * 31)[:149]
    limit = 128 if model == "mock" else 12
    expected = oracle(prompt, limit)
    observed = model != "mock" or observe_mock
    with device_process(model, observed) as (worker, control):
        device = http.listen_port(worker.stdout, b"DEVICE")
        with child(binary, "--serve-spec", "0", str(device), "--kv-events") as host:
            port = http.listen_port(host.stdout)
            cold = sample(port, 1, prompt, limit)
            warm = sample(port, 2, prompt, limit)
            assert cold == warm == expected, (cold, warm, expected)
            final = http.wait_metrics(port, **http.IDLE, terminals=2)
            assert final["hits"] >= 128 and final["spec_proposed"] > 0
            if observed:
                trial = late_stop(port, prompt, expected, control)
                if model != "mock":
                    assert trial["narrow"]["tensors"] == trial["wide"]["tensors"] == 56
                final["late_cancel"] = trial
            else:
                assert final["spec_accepted"] > 0
                final = pressure(port)
            http.request_json(port, "POST", "/drain", status=202)
    return final


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    if sys.argv[1:2] == ["--observe-worker"]:
        del sys.argv[1]
        with socket.socket(fileno=int(sys.argv.pop(1))) as link:
            observe_worker(link)
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", default="mock")
    args = parser.parse_args()
    binary = args.binary.resolve()
    worker_fences()
    print(json.dumps({"fault_checkpoint": faults(binary), "worker": exercise_worker(binary, args.model)}))
