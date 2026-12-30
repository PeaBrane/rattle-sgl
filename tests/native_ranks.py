"""Drive both TP2 sockets of the Rust executor, with an optional checked host."""

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
import select
import socket
import struct

from tests import reactor
from tests.native_device import check_prefix, device_ports
from tests.reactor_worker import child
from tests.tp_reactor import (
    ABORT, COMMIT, DONE, FINISH, HEADER, LIMIT, PACKET, PAGES, PERMIT,
    PREPARE, READY, RELEASE, WIDTH,
)
from tests.wire import _row


def command(worker):
    return worker, "--mode", "tp", "--port", "0", "--rank-port", "0", "--model", "mock"


@contextmanager
def pair(worker, *, failure=None):
    with ExitStack() as stack:
        proc = reactor.start_process(stack, *command(worker), capture_stderr=True)
        links, readers = [], []
        with ExitStack() as endpoints:
            for rank, port in enumerate(device_ports(proc, 2)):
                link = endpoints.enter_context(socket.create_connection((reactor.HOST, port), reactor.TIMEOUT))
                reader = endpoints.enter_context(link.makefile("rb"))
                link.sendall(struct.pack("<4I", 0x54503200 + rank, PAGES, WIDTH, LIMIT))
                hello = reader.read(20)
                assert len(hello) == 20 and hello[:4] == b"RDY3" and any(hello[4:12]), hello
                if rank == 0:
                    group = hello
                else:
                    assert hello == group, (hello, group)
                links.append(link)
                readers.append(reader)
            yield links, readers
            if failure:
                assert proc.wait(timeout=reactor.TIMEOUT) == 1
                error = proc.stderr.read()
                assert failure in error, error
                for reader in readers:
                    assert reader.read(1) == b"", "failed plan returned an extra receipt"
        if not failure:
            assert proc.wait(timeout=reactor.TIMEOUT) == 0, proc.stderr.read()


def prepare(seq, *rows):
    return HEADER.pack(seq, PREPARE, len(rows)) + b"".join(rows)


def send(team, frame, *, hold=False):
    links, _ = team
    links[0].sendall(frame)
    if hold:
        assert not select.select(links, [], [], 0.03)[0], "one rank advanced without its peer"
    links[1].sendall(frame)


def receive(team, seq, code, value, predictions=()):
    _, readers = team
    for rank, reader in enumerate(readers):
        for rid, ticket, history in predictions:
            token, = reactor.expected_tokens(history, 1)
            actual = PACKET.unpack(reader.read(PACKET.size))
            assert actual == (seq, rid, ticket, token, 2 * rank), actual
        receipt = PACKET.unpack(reader.read(PACKET.size))
        assert receipt == (seq, 0, value, code, 2 * rank + 1), receipt


def plan(team, seq, rows, permits, predictions=()):
    send(team, prepare(seq, *rows), hold=seq == 1)
    receive(team, seq, READY, 2)
    for i in range(permits):
        send(team, HEADER.pack(seq, PERMIT, i), hold=seq == 2)
        receive(team, seq, DONE, i)
    decision = COMMIT if predictions else ABORT
    send(team, HEADER.pack(seq, FINISH, decision), hold=seq == 4)
    receive(team, seq, RELEASE, decision, predictions)


def check_retirement(worker):
    with pair(worker) as team:
        # Abort before launch, after both stores write, and after the final permit.
        for permits in range(3):
            seq = permits + 1
            plan(team, seq, [_row(seq, seq, 0, [17], [500] * WIDTH)], permits)
        prefix = list(range(WIDTH))
        plan(team, 4, [_row(4, 4, 0, [17], prefix)], 2, [(4, 4, prefix)])
        # A shared read-only page, independent writable tails and a reserved suffix.
        ticket = 1 << 40
        plan(team, 5, [
            _row(5, ticket, WIDTH, [17, 3, 99], [41, 42]),
            _row(6, ticket + 1, WIDTH, [17, 1], [131071]),
        ], 2, [(5, ticket, prefix + [41, 42]), (6, ticket + 1, prefix + [131071])])


def check_failures(worker):
    with ExitStack() as stack:
        proc = reactor.start_process(stack, *command(worker), capture_stderr=True)
        for rank, port in enumerate(device_ports(proc, 2)):
            link = stack.enter_context(socket.create_connection((reactor.HOST, port), reactor.TIMEOUT))
            link.sendall(struct.pack("<4I", 0x54503200 + rank, PAGES - rank, WIDTH, LIMIT))
            ready = stack.enter_context(link.makefile("rb")).read(20)
            if rank == 0:
                assert ready.startswith(b"RDY3"), ready
            else:
                assert ready == b"", ready
        assert proc.wait(timeout=reactor.TIMEOUT) == 1
        assert b"mismatched TP2 layout" in proc.stderr.read()

    row = _row(1, 1, 0, [17, 3], [101])
    frame = prepare(1, row)
    with pair(worker, failure=b"commands disagree") as (links, _):
        links[0].sendall(frame)
        links[1].sendall(prepare(1, _row(1, 1, 0, [17, 4], [101])))
    with pair(worker, failure=b"commands disagree") as team:
        send(team, frame)
        receive(team, 1, READY, 2)
        links, _ = team
        links[0].sendall(HEADER.pack(1, PERMIT, 0))
        links[1].sendall(HEADER.pack(1, FINISH, ABORT))
    with pair(worker, failure=b"stale TP2 plan") as team:
        send(team, prepare(2, row))
    for bad, reason in (
        (prepare(1, row, _row(2, 2, 0, [17], [31])), b"aliased device write"),
        (prepare(1, _row(1, 1, 0, [17], [131072])), b"invalid TP2 input"),
        (prepare(1, _row(1, 1, 0, range(9), range(129))), b"invalid TP2 input"),
    ):
        with pair(worker, failure=reason) as (links, _):
            # A malformed frame must stop a sibling blocked in a read.
            links[1].sendall(bad)
    for bad in (HEADER.pack(1, PERMIT, 1), HEADER.pack(2, PERMIT, 0), HEADER.pack(1, FINISH, COMMIT)):
        with pair(worker, failure=b"out-of-order") as team:
            send(team, frame)
            receive(team, 1, READY, 2)
            send(team, bad)
    with pair(worker, failure=b"out-of-order") as team:
        send(team, frame)
        receive(team, 1, READY, 2)
        send(team, HEADER.pack(1, PERMIT, 0))
        receive(team, 1, DONE, 0)
        send(team, HEADER.pack(1, PERMIT, 0))
    with pair(worker, failure=b"stale TP2 plan") as team:
        plan(team, 1, [row], 0)
        send(team, prepare(2, row))
    with pair(worker, failure=b"disconnect during plan") as team:
        send(team, frame)
        receive(team, 1, READY, 2)
        team[0][1].shutdown(socket.SHUT_WR)


def check_host(binary, worker):
    with child(*command(worker)) as device:
        ports = device_ports(device, 2)
        with child(binary, "--serve-tp2", "0", *map(str, ports), "--kv-events") as host:
            port = reactor.listen_port(host.stdout)
            check_prefix(port, "tp")
            reactor.request_json(port, "POST", "/drain", status=202)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executor", required=True, type=lambda name: Path(name).resolve())
    parser.add_argument("--binary", type=lambda name: Path(name).resolve())
    args = parser.parse_args()
    check_retirement(args.executor)
    check_failures(args.executor)
    if args.binary:
        check_host(args.binary, args.executor)
    print("Native TP2 paired worker passed", "with checked host" if args.binary else "on loopback")
