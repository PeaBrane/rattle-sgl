"""Exercise SPC1 fault handling and cancellation with the Rust CPU mock."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import socket
import struct

from tests import reactor as http
from tests.executor import executor_command
from tests.wire import CONFIG, COUNT, ROW, _read_batch, _read_exact
from tests.reactor import check_events
from tests.reactor_worker import child, sample


HEADER = CONFIG.pack(0x53504331, 256, 16, 8)
GRANT = struct.Struct("<QQQII")
REPLY = struct.Struct("<QQQ6I")


@contextmanager
def spec_link(worker):
    with child(*executor_command("mock", "spec", worker=worker)) as proc:
        port = http.listen_port(proc.stdout, b"DEVICE")
        with socket.create_connection((http.HOST, port), timeout=http.TIMEOUT) as link:
            with link.makefile("rb") as replies:
                yield link, replies


class Relay:
    """Relay the exact host bytes to Rust and let the test hold or replace replies."""

    def __init__(self, link, stream, executor, replies):
        self.link, self.stream = link, stream
        self.executor, self.replies = executor, replies
        self.frame = bytearray()
        assert self.read(CONFIG.size) == HEADER
        ready = self.exchange(4)
        assert ready == b"SPC1"
        self.send(ready)

    def read(self, size):
        data = _read_exact(self.stream, size)
        self.frame.extend(data)
        return data

    def exchange(self, size):
        self.executor.sendall(self.frame)
        self.frame.clear()
        return _read_exact(self.replies, size)

    def batch(self):
        count, = COUNT.unpack(self.read(COUNT.size))
        assert 1 <= count <= 8
        widths = struct.unpack(f"<{count}I", self.read(count * COUNT.size))
        rows = _read_batch(self, count, 256, 16)
        replies = REPLY.iter_unpack(self.exchange(count * REPLY.size))
        batch = {}
        for row, width, reply in zip(rows, widths, replies, strict=True):
            assert reply[:4] == (row.rid, row.ticket, 0, width + 1)
            assert not any(reply[5 + width:])
            batch[row.rid] = row, width, reply
        return batch

    def grant(self, row, start=None):
        assert COUNT.unpack(self.read(COUNT.size)) == (0,)
        rid, ticket, grant, clear, end = GRANT.unpack(self.read(GRANT.size))
        assert (rid, ticket, end) == (row.rid, row.ticket, row.start + len(row.tokens))
        assert grant > ticket and (start is None or clear == start)
        reply = self.exchange(REPLY.size)
        assert REPLY.unpack(reply) == (rid, ticket, grant, 1, clear, end, 0, 0, 0)
        return reply

    def send(self, *frames):
        self.link.sendall(b"".join(frames))


def worker_fences(worker):
    # Read a physical mock slot through the next causal prediction. Probe in
    # descending order because each probe overwrites its own destination.
    tokens = [7, 8, 9, 10]
    for wide in (False, True):
        with spec_link(worker) as (link, replies):
            link.sendall(HEADER)
            assert _read_exact(replies, 4) == b"SPC1"
            link.sendall(struct.pack("<II", 1, 2) + ROW.pack(10, 1, 0, 1, 4)
                         + struct.pack("<5I", 3, *tokens))
            actual = REPLY.unpack(_read_exact(replies, REPLY.size))
            predictions = [http.expected_tokens(tokens[:i], 1)[0] for i in (2, 3, 4)]
            assert actual == (10, 1, 0, 3, *predictions, 0, 0)
            for grant, start in enumerate((3, 0) if wide else (3,), 2):
                link.sendall(COUNT.pack(0) + GRANT.pack(10, 1, grant, start, 4))
                ack = REPLY.unpack(_read_exact(replies, REPLY.size))
                assert ack == (10, 1, grant, 1, start, 4, 0, 0, 0)
            for ticket, pos in enumerate(range(4, 0, -1), 4):
                link.sendall(struct.pack("<II", 1, 0) + ROW.pack(11, ticket, pos, 1, 1)
                             + struct.pack("<II", 3, 0))
                kept, = http.expected_tokens(tokens[:pos] + [0], 1)
                assert kept != 97  # A zero slot followed by token zero predicts 97.
                expected = 97 if wide or pos == 4 else kept
                reply = REPLY.unpack(_read_exact(replies, REPLY.size))
                assert reply == (11, ticket, 0, 1, expected, 0, 0, 0, 0), (wide, pos, reply)


def reject_invalid(worker):
    launch = struct.pack("<II", 1, 2) + ROW.pack(10, 1, 0, 1, 4) + struct.pack("<5I", 3, 7, 8, 9, 10)
    oversized = struct.pack("<II", 1, 5) + ROW.pack(10, 1, 0, 1, 6) + struct.pack("<7I", 3, *range(6))
    narrow = COUNT.pack(0) + GRANT.pack(10, 1, 2, 3, 4)
    wide = COUNT.pack(0) + GRANT.pack(10, 1, 3, 0, 4)
    later = struct.pack("<II", 1, 0) + ROW.pack(11, 4, 0, 1, 1) + struct.pack("<II", 3, 1)
    for valid, invalid, reason in (
        ([], oversized, b"invalid speculative extent"),
        ([], struct.pack("<II", 1, 4) + launch[8:], b"invalid speculative extent"),
        ([launch], launch, b"missing speculative cleanup"),
        ([launch], COUNT.pack(0) + GRANT.pack(10, 1, 1, 2, 4), b"stale speculative grant"),
        ([launch], COUNT.pack(0) + GRANT.pack(11, 1, 2, 2, 4), b"unknown speculative launch"),
        ([launch], COUNT.pack(0) + GRANT.pack(10, 1, 2, 1, 4), b"invalid speculative cleanup"),
        ([launch], COUNT.pack(0) + GRANT.pack(10, 1, 2, 3, 5), b"invalid speculative cleanup"),
        ([launch, narrow], COUNT.pack(0) + GRANT.pack(10, 1, 3, 2, 4), b"invalid speculative rollback"),
        ([launch, narrow, wide, later], COUNT.pack(0) + GRANT.pack(10, 1, 5, 0, 4),
         b"unknown speculative launch"),
    ):
        with ExitStack() as stack:
            command = executor_command("mock", "spec", worker=worker)
            proc = http.start_process(stack, *command, capture_stderr=True)
            port = http.listen_port(proc.stdout, b"DEVICE")
            link = stack.enter_context(socket.create_connection((http.HOST, port), timeout=http.TIMEOUT))
            replies = stack.enter_context(link.makefile("rb"))
            link.sendall(HEADER)
            assert _read_exact(replies, 4) == b"SPC1"
            for frame in valid:
                link.sendall(frame)
                _read_exact(replies, REPLY.size)
            link.sendall(invalid)
            assert replies.read(1) == b""
            assert proc.wait(timeout=http.TIMEOUT) == 1
            error = proc.stderr.read()
            assert reason in error, error


@contextmanager
def fixture(binary, *flags, worker=None):
    with spec_link(worker) as (executor, replies), ExitStack() as stack:
        listener = http.listener(stack, http.TIMEOUT)
        proc = stack.enter_context(child(
            binary, "--serve-spec", "0", str(listener.getsockname()[1]), "--kv-events", *flags,
        ))
        device = Relay(*http.accept_lane(stack, listener, http.TIMEOUT), executor, replies)
        yield http.listen_port(proc.stdout), device


def faults(binary, worker):
    base = list(range(1000, 1016))
    prompts = {
        rid: base + (list(range(100 * rid, 100 * rid + 5)) * 3)[:14]
        for rid in range(2, 10)
    }
    with fixture(binary, worker=worker) as (port, d), ExitStack() as stack:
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

        # Script only the predictions. The mock has already populated KV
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


def single(port, device, rid, prompt, expected):
    with http.generate(port, rid, prompt, len(expected)) as stream:
        while True:
            batch = device.batch()
            assert list(batch) == [rid]
            row, width, reply = batch[rid]
            device.send(REPLY.pack(*reply))
            end = row.start + len(row.tokens)
            if width:
                receipt = device.grant(row)
                end = REPLY.unpack(receipt)[4]
                device.send(receipt)
            # A completed input span predicts one more (uncached) token.
            if end + 1 >= len(prompt) + len(expected):
                break
        check_events(stream, rid, expected)


def late_stop(binary, worker, prompt, expected):
    with fixture(binary, worker=worker) as (port, device):
        single(port, device, 1, prompt, expected)
        single(port, device, 2, prompt, expected)
        base = (len(prompt) - 1) // 16 * 16
        trial = prompt[:base] + prompt[-15:]
        with http.generate(port, 30, prompt, 1) as barrier:
            _, width, reply = device.batch()[30]
            assert width == 0
            with (http.generate(port, 31, trial, 12) as stopped,
                  http.generate(port, 32, prompt, 1) as peer):
                http.wait_metrics(port, active=1, waiting=2, inflight=1)
                device.send(REPLY.pack(*reply))
                check_events(barrier, 30, expected[:1])
                batch = device.batch()
                assert list(batch) == [31, 32]
                row, width, verify = batch[31]
                other, ordinary, result = batch[32]
                assert width > 0 and ordinary == 0 and row.start == other.start == base
                shared = base // 16
                assert row.pages[:shared] == other.pages[:shared]
                assert set(row.pages[shared:]).isdisjoint(other.pages)
                device.send(REPLY.pack(*verify), REPLY.pack(*result))
                narrow = device.grant(row)
                _, _, grant, _, clear, end, *_ = REPLY.unpack(narrow)
                assert end >= base + 16 and end - width <= clear <= end
                check_events(peer, 32, expected[:1])
                held = http.wait_metrics(port, active=1, inflight=1, terminals=4)
                assert held["pinned"] == (end + 15) // 16
                cache = http.request_json(port, "GET", "/cache")
                http.cancel(port, 31, stopped)
                pins = dict(active=1, inflight=1, terminals=5, cancelled=1,
                            pinned=held["pinned"], committed=held["committed"])
                http.wait_metrics(port, **pins, spec_rescrubs=0)
                device.send(narrow)
                wide = device.grant(row, base)
                assert REPLY.unpack(wide)[2] > grant and clear > base
                http.wait_metrics(port, **pins, spec_rescrubs=1)
                device.send(wide)
        drained = http.wait_metrics(port, **http.IDLE, terminals=5, cancelled=1, stale=0)
        assert http.request_json(port, "GET", "/cache") == cache
        single(port, device, 33, prompt, expected)
        final = http.wait_metrics(port, **http.IDLE, terminals=6, cancelled=1, stale=0)
        assert final["hits"] - drained["hits"] == base
        http.request_json(port, "POST", "/drain", status=202)
        return dict(narrow=REPLY.unpack(narrow), wide=REPLY.unpack(wide), final=final)


def exercise_worker(binary, worker, *, observe_mock=False):
    prompt = ([17, 23, 31, 41, 47] * 31)[:149]
    limit = 128
    expected = http.expected_tokens(prompt, limit)
    cancellation = late_stop(binary, worker, prompt, expected)
    if observe_mock:
        return {"late_cancel": cancellation}
    with child(*executor_command("mock", "spec", worker=worker)) as proc:
        device = http.listen_port(proc.stdout, b"DEVICE")
        with child(binary, "--serve-spec", "0", str(device), "--kv-events") as host:
            port = http.listen_port(host.stdout)
            cold = sample(port, 1, prompt, limit)
            warm = sample(port, 2, prompt, limit)
            assert cold == warm == expected, (cold, warm, expected)
            final = http.wait_metrics(port, **http.IDLE, terminals=2)
            assert final["hits"] >= 128 and final["spec_proposed"] > 0
            assert final["spec_accepted"] > 0
            final = pressure(port)
            http.request_json(port, "POST", "/drain", status=202)
    return {**final, "late_cancel": cancellation}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--model", choices=("mock",), default="mock")
    parser.add_argument("--observe-mock", action="store_true",
                        help="exercise late cancellation during cleanup instead of cache pressure")
    args = parser.parse_args()
    binary = args.binary.resolve()
    reject_invalid(args.worker)
    worker_fences(args.worker)
    print(json.dumps({"fault_checkpoint": faults(binary, args.worker),
                      "worker": exercise_worker(binary, args.worker, observe_mock=args.observe_mock)}))
