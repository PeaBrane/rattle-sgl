"""Exercise the PyO3 worker and real Qwen packing on CPU. Only tensor/driver operations are fake."""

import argparse
import os
from pathlib import Path
import select
import shutil
import socket
import struct
import subprocess
import sys
import tempfile


FIXTURES = Path(__file__).resolve().parent
# Two graph buckets, a noncontiguous page crossing, a full pool and a shared prefix.
BATCHES = [
    [(0, [0], [51])],
    [(0, [1], [52]), (0, [2], [71])],
    [(7, [0, 3, 6], [61, 62, 63]), (4, [0, 7], [81])],
    [(0, [0, 1, 2, 3], list(range(1, 17))), (0, [4, 5, 6, 7], list(range(47, 63)))],
    [(5, [0, 1], [91]), (5, [0, 2], [92])],
]


def exchange(link, scenario):
    pipeline = scenario != "sync"
    link.sendall(struct.pack("<4I", 0x53474C33 if pipeline else 0x53474C32, 8, 4, 2))
    with link.makefile("rb") as replies:
        if scenario == "mismatch":
            assert not replies.read(1), "worker accepted an unknown plugin ABI"
            return
        assert replies.read(4) == b"RDY2"
        expected = bytearray()
        for batch, rows in enumerate(BATCHES[:1] if scenario == "cold" else BATCHES):
            frame = bytearray(struct.pack("<I", len(rows)))
            if pipeline:
                single = all(len(tokens) == 1 for _, _, tokens in rows)
                frame.extend(struct.pack("<I", len(rows) if single else 0))
            for rid, (start, pages, tokens) in enumerate(rows, 2 * batch + 1):
                frame.extend(struct.pack("<QQIII", rid, rid + 10, start, len(pages), len(tokens)))
                words = pages + tokens
                if pipeline:
                    words.extend(pages[p // 4] * 4 + p % 4 for p in range(start, start + len(tokens)))
                frame.extend(struct.pack(f"<{len(words)}I", *words))
                expected.extend(struct.pack("<QQII", rid, rid + 10, tokens[-1], 0))
            link.sendall(frame)
        link.shutdown(socket.SHUT_WR)
        assert replies.read() == (b"" if scenario == "cold" else expected)


def run(binary, root, scenario, env):
    mode = "compute" if scenario == "sync" else "pipeline"
    with subprocess.Popen([binary, "--model", scenario, "--mode", mode], cwd=root, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            assert select.select([proc.stdout], [], [], 10)[0], "startup timeout"
            tag, port = proc.stdout.readline().split()
            assert tag == b"DEVICE"
            with socket.create_connection(("127.0.0.1", int(port)), timeout=10) as link:
                exchange(link, scenario)
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            log = proc.stderr.read().decode()
            print(scenario, proc.returncode, log, flush=True)
    if scenario == "mismatch":
        assert proc.returncode == 1 and "unsupported Qwen pipeline ABI" in log
    elif scenario == "cold":
        assert proc.returncode == 1 and "pipeline graph not warmed" in log
    else:
        assert proc.returncode == 0
        if mode == "pipeline":
            assert f"submissions={len(BATCHES)} fences={len(BATCHES)}" in log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executor", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions are required")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        driver = root / "libcuda.so.1"
        mac = sys.platform == "darwin"
        flags = ["-dynamiclib", "-undefined", "dynamic_lookup"] if mac else ["-shared", "-fPIC"]
        subprocess.run(["cc", *flags, FIXTURES / "driver.c", "-o", driver], check=True)
        (root / "serving").mkdir()
        (root / "serving/__init__.py").touch()
        shutil.copyfile(FIXTURES / "plugin.py", root / "serving/qwen.py")
        env = dict(os.environ, PYTHONHOME=sys.base_prefix, PYTHONPATH=tmp, PYTHONDONTWRITEBYTECODE="1",
                   DRIVER=str(driver), SOURCE_QWEN=str(FIXTURES.parents[1] / "serving/qwen.py"))
        key = "DYLD_LIBRARY_PATH" if mac else "LD_LIBRARY_PATH"
        env[key] = os.pathsep.join(filter(None, [tmp, env.get(key)]))
        for scenario in ("sync", "pipeline", "mismatch", "cold"):
            run(args.executor.resolve(strict=True), root, scenario, env)


if __name__ == "__main__":
    main()
