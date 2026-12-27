"""Fail an embedded plugin after real CUDA submission, before it returns a result."""

import argparse
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import tempfile

from tests.test_compute_worker import _batch, _row


PLUGIN = """
import torch

class Injected(SystemExit):
    def __str__(self):
        return "failure fenced" if self.event.query() else "premature error"

class Model:
    def __init__(self, device, pages, width):
        self.stream = torch.cuda.Stream(device=device)
        self.pool = torch.empty((pages, width, 8), device=device, dtype=torch.int64)
        self.calls = 0

    def launch(self, packed, sizes):
        self.calls += 1
        with torch.cuda.stream(self.stream):
            out = torch.empty(1, dtype=torch.int64, pin_memory=True)
            self.pool.zero_()
            # Warm the exact copy and event path before delaying its stream.
            torch.cuda._sleep(1 if self.calls <= 3 else 400_000_000)
            out.copy_(self.pool.flatten()[:1], non_blocking=True)
            event = self.stream.record_event()
            if self.calls <= 3:
                return out
            assert not event.query(), "fixture did not leave work in flight"
            error = Injected(0)
            error.event = event
            raise error

def open_device(path, device, pages, width):
    model = Model(device, pages, width)
    return model, model.stream.cuda_stream, 4096, 151936, [(model.pool.data_ptr(), model.pool.nbytes)]
"""


def check(worker):
    with tempfile.TemporaryDirectory() as root:
        package = Path(root) / "serving"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "qwen.py").write_text(PLUGIN)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (root, os.getenv("PYTHONPATH")))))
        with subprocess.Popen([worker, "--model", "inject"], env=env, cwd=root,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                assert select.select([proc.stdout], [], [], 10)[0]
                tag, port = proc.stdout.readline(128).split()
                assert tag == b"DEVICE"
                with socket.create_connection(("127.0.0.1", int(port)), timeout=45) as link:
                    link.sendall(struct.pack("<IIII", 0x53474C32, 4, 16, 1))
                    assert link.recv(4, socket.MSG_WAITALL) == b"RDY2"
                    link.sendall(_batch(_row(1, 1, 0, [0], [100])))
                    assert link.recv(1) == b"", "failed launch published a receipt"
                _, log = proc.communicate(timeout=10)
                assert proc.returncode == 1 and b"failure fenced" in log, (proc.returncode, log[-1024:])
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)
    print("CUDA exception fenced, no acknowledgement, worker exited with failure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path)
    check(parser.parse_args().worker.resolve())
