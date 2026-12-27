"""Record a live split worker and replay identical batches on fresh reference pools."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from io import BytesIO
import json
import select
import socket
import struct
import sys
from threading import Event
from types import SimpleNamespace

from serving import pd_device
from serving.compute_worker import CONFIG, COUNT, REPLY, ROW, _read_batch, _read_exact
from serving.pd_device import LANES, MAGIC
from tests import reactor
from tests.native_device import device_ports
from tests.reactor_worker import child


def connect(stack, port, config):
    link = stack.enter_context(socket.create_connection((reactor.HOST, port), timeout=500))
    link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    replies = stack.enter_context(link.makefile("rb"))
    link.sendall(config)
    ready = _read_exact(replies, 20)
    assert ready[:4] == b"RDY3", ready
    return link, replies, ready


def capture(listener, port, lane, configs, tape, stop):
    while not select.select([listener], [], [], 0.1)[0]:
        if stop.is_set():
            return
    with ExitStack() as stack:
        host = stack.enter_context(listener.accept()[0])
        host.settimeout(500)
        reader = stack.enter_context(host.makefile("rb"))
        config = _read_exact(reader, CONFIG.size)
        magic, pages, width, limit = CONFIG.unpack(config)
        assert magic == MAGIC + lane and 0 < pages * width <= 1 << 18 and 0 < limit <= 8
        worker, replies, ready = connect(stack, port, config)
        configs[lane] = config.hex()
        host.sendall(ready)
        while prefix := reader.read(COUNT.size):
            count, = COUNT.unpack(prefix)
            assert 0 < count <= limit
            frame = bytearray(prefix)
            identities = []
            for _ in range(count):
                header = _read_exact(reader, ROW.size)
                rid, ticket, start, n, length = ROW.unpack(header)
                assert 0 < n <= pages and 0 < length <= n * width - start
                frame.extend(header)
                frame.extend(_read_exact(reader, (n + length) * COUNT.size))
                identities.append((rid, ticket))
            worker.sendall(frame)
            reply = _read_exact(replies, count * REPLY.size)
            assert [row[:2] for row in REPLY.iter_unpack(reply)] == identities
            # Before the host can issue a dependent launch, this receipt is on
            # the tape. Concurrent disjoint grants may finish in either order.
            tape.append((lane, frame.hex(), reply.hex()))
            host.sendall(reply)


@contextmanager
def record(ports, report):
    stop = Event()
    configs = report["configs"] = [None] * len(LANES)
    tape = report["batches"] = []
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=len(LANES)) as pool:
        jobs = []
        for lane, port in enumerate(ports):
            listener = stack.enter_context(socket.socket())
            listener.bind((reactor.HOST, 0))
            listener.listen(1)
            listener.settimeout(500)
            jobs.append(pool.submit(capture, listener, port, lane, configs, tape, stop))
            ports[lane] = listener.getsockname()[1]
        try:
            yield
        finally:
            # Unblock accept on lanes the host never reached during startup.
            stop.set()
    for job in jobs:
        job.result()
    assert {lane for lane, _, _ in tape} == set(range(len(LANES)))


class ReplayFormatError(AssertionError):
    def __init__(self, index, lane, reason):
        self.index, self.lane = index, lane
        super().__init__(index, lane, str(reason))


class ReplayMismatch(AssertionError):
    def __init__(self, index, lane, row, expected, actual):
        self.index, self.lane, self.row = index, lane, row
        self.expected, self.actual = expected, actual
        self.detail = dict(index=index, lane=lane, row=row, expected=expected, actual=actual)
        super().__init__(self.detail)


def decoded(report):
    for index, (lane, frame, reply) in enumerate(report["batches"]):
        try:
            raw = bytes.fromhex(frame)
            expected = bytes.fromhex(reply)
            stream = BytesIO(raw)
            _, pages, width, limit = CONFIG.unpack(bytes.fromhex(report["configs"][lane]))
            count, = COUNT.unpack(_read_exact(stream, COUNT.size))
            if not 0 < count <= limit:
                raise ValueError("invalid recorded batch size")
            if len(expected) != count * REPLY.size:
                raise ValueError("wrong recorded reply length")
            rows = _read_batch(stream, count, pages, width)
            if stream.read(1):
                raise ValueError("trailing bytes in recorded batch")
        except (ValueError, struct.error) as exc:
            raise ReplayFormatError(index, LANES[lane], exc) from exc
        yield lane, raw, rows, expected


def summarize(arm):
    """Bind published tokens to forward rows. Copies and partial prefills also have replies."""
    _, pages, width, limit = CONFIG.unpack(bytes.fromhex(arm["configs"][0]))
    arm["layout"] = dict(pages=pages, page_size=width, batch_limit=limit)
    requests = {r["rid"]: r for r in arm["requests"]}
    batches = arm["receipts"] = []
    seen = set()
    for lane, _, rows, reply in decoded(arm):
        entries = []
        batches.append(dict(lane=LANES[lane], rows=entries))
        for row, (rid, ticket, token, eos) in zip(rows, REPLY.iter_unpack(reply), strict=True):
            assert (rid, ticket) == (row.rid, row.ticket)
            entry = dict(rid=rid, ticket=ticket, start=row.start, count=len(row.tokens),
                         pages=row.pages, token=token, eos=eos)
            entries.append(entry)
            if lane >= 2:
                continue
            request = requests[rid]
            end = row.start + len(row.tokens)
            output = end - len(request["prompt"])
            if output >= len(request["tokens"]):
                assert request["finish"] == "cancelled", entry
                continue
            assert row.tokens == (request["prompt"] + request["tokens"])[row.start:end], entry
            if output < 0:
                continue
            assert (rid, output) not in seen and not eos and request["tokens"][output] == token, entry
            seen.add((rid, output))
            entry["output_index"] = output
    assert len(seen) == sum(len(r["tokens"]) for r in requests.values())


def _location(arm, rid, output):
    history = []
    for index, batch in enumerate(arm["receipts"]):
        for i, row in enumerate(batch["rows"]):
            if row["rid"] != rid:
                continue
            history.append(index)
            if row.get("output_index") == output:
                return dict(index=index, row=i, ticket=row["ticket"], token=row["token"],
                            history=history, **batch)
    raise AssertionError(("missing forward", rid, output))


def first_difference(control, repeat):
    """First published mismatch in request order. Stop lengths may differ legitimately."""
    for left, right in zip(control["requests"], repeat["requests"], strict=True):
        if left["finish"] == "cancelled":
            continue
        for i, (a, b) in enumerate(zip(left["tokens"], right["tokens"], strict=True)):
            if a == b:
                continue
            rid = left["rid"]
            return dict(rid=rid, case=left["case"], output_index=i,
                        control=_location(control, rid, i), python=_location(repeat, rid, i))
    return None


def _margin_worker(model, ticket, observed, other):
    """Read one row before another replay can overwrite its CUDA graph output."""
    def factory(*args):
        worker, planes = pd_device._qwen(*args)

        def forward(rows):
            tokens = worker.forward(rows)
            for i, row in enumerate(rows):
                if row.ticket != ticket:
                    continue
                logits = worker.last_logits[i].float()
                values, ids = logits.topk(2)
                best, second = values.tolist()
                a, b = logits[[observed, other]].tolist()
                result = dict(rid=row.rid, ticket=ticket, argmax=tokens[i], top2_ids=ids.tolist(),
                              top2_logits=[best, second], top2_gap=best - second,
                              observed_logit=a, other_logit=b, observed_minus_other=a - b)
                print(json.dumps(result, allow_nan=False), flush=True)
            return tokens

        return SimpleNamespace(stream=worker.stream, forward=forward), planes

    pd_device.serve(model, factory=factory)


def replay(model, report, *, margin=None):
    """Fail on any differing identity, token, EOS bit or transfer reply."""
    batches = list(decoded(report))
    command = ["serving.pd_device", "--model", model]
    if margin is not None:
        command = ["tests.pd_replay", model, str(margin["ticket"]),
                   str(margin["observed"]), str(margin["other"])]
    with child(sys.executable, "-B", "-m", *command) as proc:
        ports = device_ports(proc, len(LANES))
        with ExitStack() as stack:
            links = [connect(stack, port, bytes.fromhex(config))
                     for port, config in zip(ports, report["configs"], strict=True)]
            assert len({identity for _, _, identity in links}) == 1
            for index, (lane, frame, rows, expected) in enumerate(batches):
                link, reader, _ = links[lane]
                link.sendall(frame)
                actual = _read_exact(reader, len(rows) * REPLY.size)
                if margin is not None and index == margin["index"]:
                    assert select.select([proc.stdout], [], [], 5)[0], "missing replay logits"
                    measurement = json.loads(proc.stdout.readline(2048))
                    identity = (measurement["rid"], measurement["ticket"], measurement["argmax"])
                    assert identity == REPLY.unpack_from(actual, margin["row"] * REPLY.size)[:3], identity
                    assert measurement["ticket"] == margin["ticket"], measurement
                    margin["measurement"] = measurement
                if expected == actual:
                    continue
                pairs = zip(REPLY.iter_unpack(expected), REPLY.iter_unpack(actual), strict=True)
                for i, (a, b) in enumerate(pairs):
                    if a != b:
                        raise ReplayMismatch(index, LANES[lane], i, a, b)


if __name__ == "__main__":
    _margin_worker(sys.argv[1], *map(int, sys.argv[2:]))
