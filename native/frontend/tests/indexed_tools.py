"""Run the native tool and Abort fixtures through one live local-index child."""

import argparse
from pathlib import Path
import socket
from tempfile import TemporaryDirectory

from tests.local_index import host, wait_for_polls
from tests.native_frontend import fixture, process, verify, verify_grpc, verify_tools
from tests.reactor import HOST, request_json


INSTANCE = 97


class Namespaced:
    def __init__(self, worker):
        self.worker = worker
        self.link = worker.link
        self.complete = worker.complete

    def batch(self):
        rows = self.worker.batch()
        assert all(rid >> 32 == INSTANCE and rid & 0xFFFFFFFF for rid in rows), rows
        return rows


def run(binary, route, frontend):
    with TemporaryDirectory() as tmp, host(binary, 1) as (token_port, device):
        fixture(Path(tmp), tools=True)
        with socket.socket() as reservation:
            reservation.bind((HOST, 0))
            http_port = reservation.getsockname()[1]
        with process(frontend, str(token_port), str(http_port), "mock", tmp,
                     route, str(INSTANCE), "--qwen3-tools") as server:
            wait_for_polls(token_port)
            assert request_json(http_port, "GET", "/v1/models")["data"][0]["id"] == "mock"
            worker = Namespaced(device)
            # Existing fixtures check cumulative terminal and cancellation counters.
            verify(http_port, token_port, worker)
            verify_grpc(http_port, token_port, worker)
            verify_tools(http_port, token_port, worker)
            assert server.poll() is None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("route", type=Path)
    parser.add_argument("frontend", type=Path)
    args = parser.parse_args()
    run(args.binary.resolve(), args.route.resolve(), args.frontend.resolve())
