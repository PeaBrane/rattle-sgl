"""Drive a native mock worker through the Rattle host over loopback."""

import argparse
from contextlib import ExitStack, suppress
import json
from pathlib import Path
import select
import socket
import struct
import subprocess
from time import monotonic

from tests import reactor, tier_pressure
from tests.reactor_worker import child, sample
from tests.test_compute_worker import REPLY, _batch, _row


MODES = {"compute": ("--serve", 1), "tier": ("--serve-hicache", 3),
         "spec": ("--serve-spec", 1), "pd": ("--serve-pd", 4)}
COMPUTE_CONFIG = struct.pack("<IIII", 0x53474C32, 256, 16, 8)
BATCH_HEADER = struct.Struct("<IQQIII")


def device_ports(process, lanes):
    deadline = monotonic() + reactor.TIMEOUT
    banner = b""
    while b"\n" not in banner:
        remaining = max(0, deadline - monotonic())
        assert select.select([process.stdout], [], [], remaining)[0], ("worker startup timeout", banner)
        chunk = process.stdout.read(128 - len(banner))
        assert chunk, ("worker did not print a valid banner", banner)
        banner += chunk
    tag, *ports = banner.split()
    assert tag == b"DEVICE" and len(ports) == len(set(ports)) == lanes, banner
    return [int(port) for port in ports]


def check_prefix(port, mode):
    if mode == "spec":
        prompt = ([17, 23, 31, 41, 47] * 30)[:149]
        limit = 128
    else:
        prompt = list(range(1000, 1143))
        limit = 12
    expected = reactor.expected_tokens(prompt, limit)
    assert sample(port, 1, prompt, limit) == expected, mode
    reactor.wait_metrics(port, **reactor.IDLE, terminals=1, hits=0)
    assert sample(port, 2, prompt, limit) == expected, mode
    prefix = (len(prompt) - 1) // 16 * 16
    warm = reactor.wait_metrics(port, **reactor.IDLE, terminals=2, hits=prefix)
    if mode == "spec":
        assert 0 < warm["spec_accepted"] < warm["spec_proposed"], warm

    # Recover a page completed during decode. Lazy PD can extend it locally.
    history = prompt + expected[:-1]
    published = len(history) // 16 * 16
    assert published > len(prompt)
    assert reactor.request_json(port, "GET", "/cache") == [
        [i // 16, history[i:i + 16]] for i in range(0, published, 16)
    ], mode
    fork = history[:published] + [3001, 3002]
    assert sample(port, 3, fork, 8) == reactor.expected_tokens(fork, 8), mode
    idle = reactor.wait_metrics(port, **reactor.IDLE, terminals=3, hits=prefix + published,
                                cancelled=0, stale=0)
    if mode != "pd":
        return idle

    # A suffix longer than a page sends the same decode prefix back to P.
    extension = history[:published] + list(range(3100, 3121))
    assert sample(port, 4, extension, 8) == reactor.expected_tokens(extension, 8), mode
    return reactor.wait_metrics(port, **reactor.IDLE, terminals=4, hits=prefix + 2 * published,
                                cancelled=0, stale=0)


def check_mode(host, worker, mode):
    flag, lanes = MODES[mode]
    with child(worker, "--mode", mode, "--model", "mock") as device:
        ports = device_ports(device, lanes)
        with child(host, flag, "0", *map(str, ports), "--kv-events") as process:
            port = reactor.listen_port(process.stdout)
            stats = tier_pressure.exercise(port)[-1] if mode == "tier" else check_prefix(port, mode)
            assert reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}
    return stats


def compute_reply(plans, device, replies, rid, prompt):
    """Forward one launch byte for byte and hold its real worker receipt."""
    header = plans.read(BATCH_HEADER.size)
    count, actual_id, ticket, start, pages, tokens = BATCH_HEADER.unpack(header)
    assert (count, actual_id, start, tokens) == (1, rid, 0, len(prompt)), header
    assert ticket > 0 and pages == 1
    payload = plans.read(4 * (pages + tokens))
    assert list(struct.unpack(f"<{pages + tokens}I", payload)[pages:]) == prompt
    device.sendall(header + payload)
    reply = replies.read(REPLY.size)
    assert REPLY.unpack(reply) == (rid, ticket, reactor.expected_tokens(prompt, 1)[0], 0), reply
    return reply


def check_cancel_and_drain(host, worker):
    with ExitStack() as stack:
        device = stack.enter_context(child(worker, "--mode", "compute", "--model", "mock"))
        target, = device_ports(device, 1)
        worker_link = stack.enter_context(socket.create_connection((reactor.HOST, target), reactor.TIMEOUT))
        replies = stack.enter_context(worker_link.makefile("rb"))
        listener = stack.enter_context(socket.socket())
        listener.bind((reactor.HOST, 0))
        listener.listen(1)
        listener.settimeout(reactor.TIMEOUT)
        proxy = listener.getsockname()[1]
        process = stack.enter_context(child(host, "--serve", "0", str(proxy)))
        link = stack.enter_context(listener.accept()[0])
        link.settimeout(reactor.TIMEOUT)
        plans = stack.enter_context(link.makefile("rb"))
        config = plans.read(len(COMPUTE_CONFIG))
        assert config == COMPUTE_CONFIG, config
        worker_link.sendall(config)
        ready = replies.read(4)
        assert ready == b"RDY2", ready
        link.sendall(ready)

        port = reactor.listen_port(process.stdout)
        prompt = [1701, 1702, 1703]
        with reactor.generate(port, 1, prompt, 2) as stream:
            late = compute_reply(plans, worker_link, replies, 1, prompt)
            assert reactor.request_json(port, "DELETE", "/generate/1") == {"cancelled": True}
            reactor.finish(stream, 1, "cancelled")
            reactor.wait_metrics(port, active=1, inflight=1, pinned=1, terminals=1, cancelled=1)
            link.sendall(late)
        idle = reactor.wait_metrics(port, **reactor.IDLE, terminals=1, cancelled=1, stale=0)

        with reactor.generate(port, 2, prompt, 1) as stream:
            receipt = compute_reply(plans, worker_link, replies, 2, prompt)
            assert reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}
            with reactor.generate(port, 3, prompt, 1, status=503):
                pass
            reactor.wait_metrics(port, active=1, inflight=1, pinned=1, terminals=1)
            link.sendall(receipt)
            token = reactor.expected_tokens(prompt, 1)[0]
            assert reactor.read_event(stream) == {"id": 2, "token": token}
            reactor.finish(stream, 2, "length")
    return idle


def check_reject_batch(worker):
    # The first row shares a committed prefix. The second illegally writes
    # to it, so the entire batch must be rejected without any receipt.
    with subprocess.Popen([worker, "--mode", "compute", "--model", "mock"], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0) as process:
        try:
            port, = device_ports(process, 1)
            with (socket.create_connection((reactor.HOST, port), reactor.TIMEOUT) as link,
                  link.makefile("rb") as replies):
                prefix = list(range(100, 116))
                link.sendall(COMPUTE_CONFIG + _batch(_row(1, 101, 0, (0,), prefix)))
                assert replies.read(4) == b"RDY2"
                assert REPLY.unpack(replies.read(REPLY.size)) == (
                    1, 101, reactor.expected_tokens(prefix, 1)[0], 0,
                )
                link.sendall(_batch(_row(2, 102, 16, (0, 1), (17,)),
                                    _row(3, 103, 0, (0,), (18,))))
                with suppress(ConnectionResetError):
                    assert replies.read(1) == b"", "malformed batch received a reply"
            _, error = process.communicate(timeout=reactor.TIMEOUT)
            assert process.returncode != 0, error
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=reactor.TIMEOUT)


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("worker", type=Path)
    args = parser.parse_args()
    host, worker = args.host.resolve(), args.worker.resolve()
    report = {mode: check_mode(host, worker, mode) for mode in MODES}
    report["cancel_and_drain"] = check_cancel_and_drain(host, worker)
    check_reject_batch(worker)
    report["rejected_batch"] = True
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
