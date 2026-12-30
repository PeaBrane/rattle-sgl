"""Exercise the Rattle HTTP reactor and worker wire protocol over loopback."""

import argparse
from contextlib import ExitStack, closing, contextmanager
from http.client import HTTPConnection
import json
from pathlib import Path
import select
import socket
import struct
import subprocess
from time import monotonic, sleep

from tests.fixtures.driver import PageChecksums, Row


HOST = "127.0.0.1"
TIMEOUT = 10
IDLE = dict(active=0, waiting=0, pinned=0, committed=0, inflight=0)


class Worker:
    """Hold replies until the test observes the corresponding host state."""

    def __init__(self, link, reader):
        self.link = link
        self.reader = reader
        magic, self.pages, self.width, self.limit = self.unpack("4I")
        assert magic == 0x53474C32, hex(magic)
        assert (self.pages, self.width, self.limit) == (256, 16, 8)
        link.sendall(b"RDY2")
        self.checksums = PageChecksums(self.pages, self.width)

    def unpack(self, fmt):
        layout = struct.Struct("<" + fmt)
        data = self.reader.read(layout.size)
        assert len(data) == layout.size, (fmt, data)
        return layout.unpack(data)

    def batch(self):
        count, = self.unpack("I")
        assert 0 < count <= self.limit, count
        rows = {}
        for _ in range(count):
            rid, ticket, start, pages, tokens = self.unpack("QQIII")
            assert rid not in rows and ticket > 0, (rid, ticket)
            assert 0 < pages <= self.pages and 0 < tokens <= 128, (pages, tokens)
            assert start + tokens <= pages * self.width, (start, tokens, pages)
            table = list(self.unpack(f"{pages}I"))
            assert len(set(table)) == pages and max(table) < self.pages, table
            rows[rid] = Row(rid, ticket, start, table, list(self.unpack(f"{tokens}I")))
        return rows

    def complete(self, row, *, eos=False):
        token, = self.checksums.record([row])
        return self.reply(row, token, eos=eos)

    def reply(self, row, token=0, *, eos=False):
        reply = struct.pack("<QQII", row.rid, row.ticket, token, eos)
        self.link.sendall(reply)
        return reply


def listener(stack, timeout=TIMEOUT):
    sock = stack.enter_context(socket.socket())
    sock.bind((HOST, 0))
    sock.listen(1)
    sock.settimeout(timeout)
    return sock


def accept_lane(stack, listener, timeout=TIMEOUT):
    link = stack.enter_context(listener.accept()[0])
    link.settimeout(timeout)
    return link, stack.enter_context(link.makefile("rb"))


def start_process(stack, *command, capture_stderr=False, pass_fds=(), timeout=TIMEOUT):
    proc = subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE if capture_stderr else None, bufsize=0, pass_fds=pass_fds,
    )
    stack.callback(proc.stdout.close)
    if proc.stderr is not None:
        stack.callback(proc.stderr.close)

    def stop():
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=timeout)

    stack.callback(stop)
    return proc


def listen_port(stdout, expected=b"LISTEN"):
    deadline = monotonic() + TIMEOUT
    line = b""
    while b"\n" not in line:
        assert select.select([stdout], [], [], max(0, deadline - monotonic()))[0], line
        chunk = stdout.read(128)
        assert chunk, f"reactor exited before LISTEN: {line!r}"
        line += chunk
        assert len(line) <= 128, line
    tag, port = line.split()
    assert tag == expected, line
    return int(port)


@contextmanager
def request(port, method, path, *, body=None, status=200):
    headers = {"Content-Type": "text/plain"} if body is not None else {}
    with closing(HTTPConnection(HOST, port, timeout=TIMEOUT)) as connection:
        connection.request(method, path, body=body, headers=headers)
        with connection.getresponse() as response:
            assert response.status == status, (method, path, response.status, response.read(1024))
            yield response


def request_json(port, method, path, **kwargs):
    with request(port, method, path, **kwargs) as response:
        assert response.headers.get_content_type() == "application/json", response.headers
        return json.loads(response.read(4096))


def generate(port, rid, prompt, limit, *, status=200):
    body = " ".join(map(str, [limit, *prompt])).encode("ascii")
    return request(port, "POST", f"/generate/{rid}", body=body, status=status)


def read_event(response):
    assert response.headers.get_content_type() == "text/event-stream", response.headers
    line = response.readline(1024)
    assert line.startswith(b"data: ") and line.endswith(b"\n"), line
    assert response.readline(2) == b"\n"
    payload = line[6:-1]
    return None if payload == b"[DONE]" else json.loads(payload)


def finish(response, rid, reason):
    assert read_event(response) == {"id": rid, "finish_reason": reason}
    assert read_event(response) is None
    assert response.read(1) == b""


def check_events(stream, rid, tokens, reason="length"):
    for token in tokens:
        assert read_event(stream) == {"id": rid, "token": token}
    finish(stream, rid, reason)


def cancel(port, rid, stream):
    assert request_json(port, "DELETE", f"/generate/{rid}") == {"cancelled": True}
    finish(stream, rid, "cancelled")


def check_prefix_cache(port, prefix):
    # These fixtures use 16-token pages and an unbranched published prefix.
    edges = request_json(port, "GET", "/cache")
    width = 16
    assert edges == [[i, prefix[i * width:(i + 1) * width]]
                     for i in range(len(prefix) // width)], edges


def wait_metrics(port, **expected):
    deadline = monotonic() + TIMEOUT
    while True:
        stats = request_json(port, "GET", "/metrics")
        if all(stats[key] == value for key, value in expected.items()):
            return stats
        assert monotonic() < deadline, (expected, stats)
        sleep(0.01)


def wait_stale(port, before):
    after = wait_metrics(port, stale=before["stale"] + 1)
    assert after == {**before, "stale": before["stale"] + 1}, (before, after)
    return after


def reject_receipt(port, link, frame):
    before = request_json(port, "GET", "/metrics")
    link.sendall(frame)
    wait_stale(port, before)


def malformed_receipt(port, link, row, *, token, eos):
    before = request_json(port, "GET", "/metrics")
    frame = struct.pack("<QQII", row.rid, row.ticket, token, eos)
    link.sendall(frame[:-1])
    assert request_json(port, "GET", "/metrics") == before
    link.sendall(frame[-1:])
    return wait_stale(port, before)


def expected_tokens(prompt, limit):
    # Recompute the causal checksum from the full history, independent of page tables.
    history = list(prompt)
    for _ in range(limit):
        state = 17
        for token in history:
            state = (state * 257 + token) % 65521
        history.append(97 + state % 26)
    return history[len(prompt):]


def complete_stream(worker, response, row, expected, prompt_length):
    rid = row.rid
    for i, token in enumerate(expected):
        if i:
            rows = worker.batch()
            assert rows.keys() == {rid}, rows
            row = rows[rid]
            assert (row.start, row.tokens) == (prompt_length + i - 1, [expected[i - 1]]), row
        worker.complete(row)
        assert read_event(response) == {"id": rid, "token": token}
    finish(response, rid, "length")


def check_prefix_and_batch(port, worker):
    prompt = list(range(1000, 1145))
    peer_prompt = [2301, 2302, 2303]
    expected = expected_tokens(prompt, 3)
    with generate(port, 1, prompt, len(expected)) as cold:
        rows = worker.batch()
        assert rows.keys() == {1}, rows
        row = rows[1]
        assert (row.start, row.tokens) == (0, prompt[:128]), row
        with generate(port, 2, peer_prompt, 1) as peer:
            wait_metrics(port, active=1, waiting=1, inflight=1, hits=0, terminals=0)
            previous_reply = worker.complete(row)
            rows = worker.batch()
            assert rows.keys() == {1, 2}, rows
            assert (rows[1].start, rows[1].tokens) == (128, prompt[128:]), rows[1]
            assert (rows[2].start, rows[2].tokens) == (0, peer_prompt), rows[2]
            before = wait_metrics(port, active=2, inflight=2, max_batch=2, terminals=0, stale=0)
            # Duplicate a completed ticket and pair a live ticket with someone else's ID.
            worker.link.sendall(previous_reply + struct.pack("<QQII", 1, rows[2].ticket, 99, 0))
            worker.link.sendall(struct.pack("<QQII", 2, rows[2].ticket, 151936, 1))
            after = wait_metrics(port, stale=3)
            assert after == {**before, "stale": 3}, (before, after)
            complete_stream(worker, peer, rows[2], expected_tokens(peer_prompt, 1), len(peer_prompt))
            complete_stream(worker, cold, rows[1], expected, len(prompt))

    wait_metrics(port, **IDLE, terminals=2, hits=0)
    with generate(port, 3, prompt, len(expected)) as warm:
        rows = worker.batch()
        assert rows.keys() == {3}, rows
        prefix = (len(prompt) - 1) // worker.width * worker.width
        assert (rows[3].start, rows[3].tokens) == (prefix, prompt[prefix:]), rows[3]
        wait_metrics(port, hits=prefix, inflight=1)
        complete_stream(worker, warm, rows[3], expected, len(prompt))
    wait_metrics(port, **IDLE, terminals=3)


def check_cancellation(port, worker):
    detached_prompt = [3200, 3201]
    stopped_prompt = list(range(4000, 4033))
    peer_prompt = [4300, 4301, 4302]
    with (
        generate(port, 4, detached_prompt, 32) as detached,
        generate(port, 5, stopped_prompt, 32) as stopped,
        generate(port, 6, peer_prompt, 1) as peer,
    ):
        rows = worker.batch()
        assert rows.keys() == {4}, rows
        detached_row = rows[4]
        before = wait_metrics(port, active=1, inflight=1, waiting=2, cancelled=0)
        assert before["pinned"] == len(detached_row.pages) > 0, before
        detached.close()
        after = wait_metrics(port, cancelled=1)
        assert after == {**before, "cancelled": 1, "terminals": 4}, (before, after)
        worker.complete(detached_row)

        rows = worker.batch()
        assert rows.keys() == {5, 6}, rows
        before = wait_metrics(port, active=2, inflight=2, waiting=0, cancelled=1)
        assert before["pinned"] == len(rows[5].pages) + len(rows[6].pages), before
        cancel(port, 5, stopped)
        after = wait_metrics(port, cancelled=2)
        assert after == {**before, "cancelled": 2, "terminals": 5}, (before, after)
        request_json(port, "DELETE", "/generate/5", status=404)
        with generate(port, 5, [1], 1, status=409):
            pass

        complete_stream(worker, peer, rows[6], expected_tokens(peer_prompt, 1), len(peer_prompt))
        wait_metrics(port, active=1, inflight=1, pinned=len(rows[5].pages), terminals=6)
        worker.complete(rows[5])

    final = wait_metrics(port, **IDLE, terminals=6, cancelled=2, stale=3, max_batch=2)
    with generate(port, 5, [2], 1, status=409):
        pass
    return final


def check_shared_cancellation(port, worker, baseline):
    prompt = list(range(1000, 1288))
    fork = prompt[:-1] + [2301]
    # The first chunk extends the warm prefix by eight pages. The fork
    # can share them only after the worker acknowledges that chunk.
    with (
        generate(port, 11, prompt, 17) as stopped,
        generate(port, 12, fork, 1) as survivor,
    ):
        first = worker.batch()[11]
        assert (first.start, first.tokens) == (144, prompt[144:272]), first
        wait_metrics(port, active=1, inflight=1, waiting=1, pinned=17, committed=19)
        earlier = worker.complete(first)
        rows = worker.batch()
        assert rows.keys() == {11, 12}, rows
        a, b = rows[11], rows[12]
        assert (a.start, a.tokens) == (272, prompt[272:]), a
        assert (b.start, b.tokens) == (272, fork[272:]), b
        assert a.pages[:-1] == b.pages[:-1] == first.pages and a.pages[-1] != b.pages[-1]
        both = wait_metrics(port, active=2, inflight=2, pinned=19, committed=20)
        request_json(port, "DELETE", "/generate/11")
        finish(stopped, 11, "cancelled")
        crossed = struct.pack("<QQII", a.rid, b.ticket, 99, 0)
        worker.link.sendall(earlier + crossed)
        held = dict(both, stale=both["stale"] + 2, cancelled=baseline["cancelled"] + 1,
                    terminals=baseline["terminals"] + 1)
        wait_metrics(port, **held)
        held = malformed_receipt(port, worker.link, a, token=99, eos=2)
        # Retire only the private page and the unallocated decode reservation.
        replay = worker.complete(a)
        wait_metrics(port, **dict(held, active=1, inflight=1, pinned=18, committed=18))
        complete_stream(worker, survivor, b, expected_tokens(fork, 1), len(fork))

    wait_metrics(port, **IDLE)
    # The cancelled full page must be recycled as storage, never as a hit.
    continuation = prompt + [42]
    with generate(port, 13, continuation, 2) as successor:
        row = worker.batch()[13]
        assert (row.start, row.tokens) == (272, continuation[272:]), row
        assert row.pages[:-1] == a.pages and row.ticket != a.ticket, row
        before = wait_metrics(port, active=1, inflight=1, pinned=19, committed=19)
        worker.link.sendall(replay + struct.pack("<QQII", row.rid, a.ticket, 99, 0))
        wait_metrics(port, **dict(before, stale=before["stale"] + 2))
        malformed_receipt(port, worker.link, a, token=99, eos=2)
        complete_stream(worker, successor, row, expected_tokens(continuation, 2), len(continuation))
    return wait_metrics(port, **IDLE, hits=baseline["hits"] + 144 + 272 + 272,
                        stale=baseline["stale"] + 6,
                        cancelled=baseline["cancelled"] + 1, terminals=baseline["terminals"] + 3)


def check_pressure(port, worker, baseline):
    stopped = baseline["cancelled"] + 128
    terminals = baseline["terminals"] + 128
    with ExitStack() as streams:
        running = streams.enter_context(generate(port, 100, [121], 32))
        held = worker.batch()[100]
        for rid in range(101, 228):
            streams.enter_context(generate(port, rid, [rid], 32))
        full = wait_metrics(port, active=1, waiting=127, inflight=1)
        with generate(port, 228, [228], 1, status=429):
            pass
        assert request_json(port, "GET", "/metrics") == full
        cancel(port, 100, running)
        # Ending the HTTP stream alone cannot free an outstanding scheduler slot.
        with generate(port, 228, [228], 1, status=429):
            pass

    wait_metrics(port, waiting=0, pinned=len(held.pages), inflight=1,
                 cancelled=stopped, terminals=terminals)
    worker.complete(held)
    wait_metrics(port, **IDLE, terminals=terminals)
    with generate(port, 228, [228], 1) as retry:
        complete_stream(worker, retry, worker.batch()[228], expected_tokens([228], 1), 1)
    return wait_metrics(port, **IDLE, cancelled=stopped, terminals=terminals + 1)


def check_drain(port, worker, process, terminals):
    with generate(port, 7, [5100], 2) as draining:
        rows = worker.batch()
        assert rows.keys() == {7}, rows
        with request(port, "GET", "/ready", status=204):
            pass
        assert request_json(port, "GET", "/routing")[0] == 1
        assert request_json(port, "POST", "/drain", status=202) == {"draining": True}
        for endpoint in ("/ready", "/routing"):
            assert request_json(port, "GET", endpoint, status=503) == {}
        with generate(port, 8, [5200], 1, status=503):
            pass
        wait_metrics(port, active=1, inflight=1, waiting=0, terminals=terminals)
        worker.complete(rows[7], eos=True)
        finish(draining, 7, "stop")
    assert process.wait(timeout=TIMEOUT) == 0, process.returncode


def check_visibility(port, worker):
    def edges():
        return request_json(port, "GET", "/cache")

    prompt = list(range(33))
    with generate(port, 1, prompt, 1) as cancelled:
        held = worker.batch()[1]
        assert edges() == []
        assert request_json(port, "DELETE", "/generate/1")["cancelled"]
        finish(cancelled, 1, "cancelled")
        worker.complete(held)
    wait_metrics(port, **IDLE)
    assert edges() == []
    with generate(port, 2, prompt, 1) as cold:
        row = worker.batch()[2]
        assert edges() == []
        complete_stream(worker, cold, row, expected_tokens(prompt, 1), len(prompt))
    first = [[0, prompt[:16]], [1, prompt[16:32]]]
    assert edges() == first
    fork = prompt[:16] + list(range(101, 118))
    with generate(port, 3, fork, 1) as warm:
        row = worker.batch()[3]
        assert row.start == 16 and edges() == first
        complete_stream(worker, warm, row, expected_tokens(fork, 1), len(fork))
    assert edges() == first + [[1, fork[16:32]]]
    return wait_metrics(port, **IDLE, terminals=3, hits=16)


def run(binary, *, events=False):
    with ExitStack() as stack:
        sock = listener(stack, TIMEOUT)
        flags = ["--kv-events"] if events else ["--route-epoch", "1"]
        process = start_process(
            stack, binary, "--serve", "0", str(sock.getsockname()[1]), *flags, timeout=TIMEOUT,
        )
        worker = Worker(*accept_lane(stack, sock, TIMEOUT))
        port = listen_port(process.stdout)
        wait_metrics(port, **IDLE, terminals=0, cancelled=0, stale=0)
        if events:
            check_visibility(port, worker)
            request_json(port, "POST", "/drain", status=202)
            assert process.wait(timeout=TIMEOUT) == 0
            print("KV snapshot cancellation, acknowledgment and fork passed")
            return
        assert request_json(port, "GET", "/cache", status=404) == {}
        check_prefix_and_batch(port, worker)
        baseline = check_cancellation(port, worker)
        baseline = check_shared_cancellation(port, worker, baseline)
        final = check_pressure(port, worker, baseline)
        check_drain(port, worker, process, final["terminals"])
    print("Rattle reactor integration passed", json.dumps(final, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    binary = parser.parse_args().binary.resolve()
    run(binary)
    run(binary, events=True)


if __name__ == "__main__":
    main()
