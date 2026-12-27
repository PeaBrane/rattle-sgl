"""Check both directions of a local NIXL copy on two GPUs without weights."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import tempfile

from tests.test_compute_worker import REPLY, _batch, _row


PLUGIN = """
import torch

class Probe:
    def __init__(self, device, pages, width):
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(self.stream):
            self.k = torch.arange(pages * width * 512, device=device, dtype=torch.int32).view(-1, 512)
            self.k += 1000000 * device
            self.v = 2 * self.k + 7

    def launch(self, packed, sizes):
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            token = torch.frombuffer(packed, dtype=torch.int32)[0].item()
            if token >= 200:
                expected = torch.arange(192 * 512, device=self.device, dtype=torch.int32).view(192, 512)
                if self.device == 1:
                    assert token in (200, 201)
                    expected[128 if token == 200 else 157:] += 1000000
                else:
                    assert token in (202, 203)
                    expected[144:160] += 2000000
                    if token == 203:
                        expected[160:163] += 1000000
                        expected[177:192] += 1000000
                assert torch.equal(self.k, expected)
                assert torch.equal(self.v, 2 * expected + 7)
                if token == 201:
                    # Make every slot distinct from the prefill copy before returning it.
                    self.k[144:160] = expected[144:160] % 1000000 + 2000000
                    self.v[144:160] = 2 * self.k[144:160] + 7
            return torch.tensor([token])

def open_device(path, device, pages, width):
    model = Probe(device, pages, width)
    planes = [(x.data_ptr(), x.nbytes) for x in (model.k, model.v)]
    return model, model.stream.cuda_stream, 4096, 151936, planes
"""


def check(worker):
    with tempfile.TemporaryDirectory() as root:
        package = Path(root) / "serving"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "qwen.py").write_text(PLUGIN)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (root, os.getenv("PYTHONPATH")))))
        with subprocess.Popen([worker, "--mode", "pd", "--model", "inject"],
                              cwd=root, stdout=subprocess.PIPE, env=env) as proc:
            try:
                assert select.select([proc.stdout], [], [], 10)[0]
                tag, *ports = proc.stdout.readline(128).split()
                assert tag == b"DEVICE" and len(ports) == 4
                with ExitStack() as stack:
                    links = []
                    for index, port in enumerate(ports):
                        conn = socket.create_connection(("127.0.0.1", int(port)), timeout=45)
                        links.append(stack.enter_context(conn))
                        conn.sendall(struct.pack("<4I", 0x50443101 + index, 12, 16, 1))
                        ready = conn.recv(20, socket.MSG_WAITALL)
                        assert len(ready) == 20 and ready[:4] == b"RDY3"
                        if index == 0:
                            identity = ready
                        assert ready == identity

                    def request(lane, ticket, start, pages, tokens, answer):
                        link = links[lane]
                        link.sendall(_batch(_row(ticket, ticket, start, pages, tokens)))
                        reply = link.recv(REPLY.size, socket.MSG_WAITALL)
                        assert reply == REPLY.pack(ticket, ticket, answer, 0), reply

                    # Two prefill chunks with Qwen's 2,048 bytes per slot per plane.
                    request(2, 1, 0, list(range(8)), [11] * 128, 0)
                    request(1, 2, 0, [0], [200], 200)
                    request(2, 3, 128, list(range(10)), [11] * 29, 0)
                    request(1, 4, 0, [0], [201], 201)
                    # Return the page completed by decode, then a discontiguous span.
                    request(3, 5, 144, list(range(10)), [11] * 16, 0)
                    request(0, 6, 0, [0], [202], 202)
                    request(3, 7, 1, [11, 10], [10] * 18, 0)
                    request(0, 8, 0, [0], [203], 203)
                assert proc.wait(timeout=10) == 0
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)
    print("Both KV planes matched on both devices, including untouched slots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path)
    check(parser.parse_args().worker.resolve())
