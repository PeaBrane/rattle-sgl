"""Exercise native graph replay, KV cleanup and tier transfers on a CPU-only driver."""

import json
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
TEST = "forward::weights::native_abi_worker"
STORAGE_TEST = "forward::weights::native_abi_storage"
# Each row owns ten noncontiguous pages. The 129-token mixed prefill forces
# scratch growth between two launches of the same 40-prediction graph.
PAGES = [[(17 + i + 31 * j) % 256 for j in range(10)] for i in range(8)]
# (start, length, draft widths, rejected suffix length, expected execution)
BATCHES = [
    (0, 8, [0] * 8, 0, "eager"),
    (8, 5, [4] * 8, 0, "replay"),
    (13, 129, [1, 2, 3, 4] * 2, 0, "eager"),
    (142, 5, [4] * 8, 4, "replay"),
    (143, 1, [0] * 8, 0, "replay"),
]


def words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def slot(pages, position):
    return 16 * pages[position // 16] + position % 16


def exchange(link, replies):
    link.sendall(words(0x53504331, 256, 16, 8))
    assert replies.read(4) == b"SPC1"
    serial = 0
    cleared = []
    for batch, (start, length, widths, reject, _) in enumerate(BATCHES, 1):
        end = start + length
        frame = bytearray(words(len(widths), *widths))
        pending = []
        expected = bytearray()
        for i, (table, draft) in enumerate(zip(PAGES, widths)):
            rid = i + 1
            serial += 1
            pages = table[:(end + 15) // 16]
            tokens = [batch * 10000 + i * 200 + j for j in range(length)]
            frame.extend(struct.pack("<QQIII", rid, serial, start, len(pages), length))
            frame.extend(words(*pages, *tokens))
            predictions = [(tokens[p - start] + 3 * p + 7 * slot(pages, p)) % 151936
                           for p in range(end - draft - 1, end)]
            expected.extend(struct.pack("<QQQI", rid, serial, 0, draft + 1))
            expected.extend(words(*predictions, *([0] * (4 - draft))))
            if draft:
                pending.append((rid, serial, pages))
        link.sendall(frame)
        assert replies.read(len(expected)) == expected, f"batch {batch} predictions"
        for rid, launch, pages in pending:
            serial += 1
            clear = end - reject
            link.sendall(struct.pack("<IQQQII", 0, rid, launch, serial, clear, end))
            ack = struct.pack("<QQQ6I", rid, launch, serial, 1, clear, end, 0, 0, 0)
            assert replies.read(len(ack)) == ack, f"batch {batch} grant {serial}"
            cleared.extend(slot(pages, p) for p in range(clear, end))
    link.shutdown(socket.SHUT_WR)
    assert replies.read() == b""
    return sorted(cleared)


def check_log(log, cleared):
    lines = log.splitlines()
    for batch, (_, _, widths, _, kind) in enumerate(BATCHES, 1):
        assert f"mock {kind} {batch * 10000} 8 {8 + sum(widths)}" in lines, batch
    actual = sorted(int(line.split()[-1]) for line in lines if line.startswith("mock cleared "))
    assert actual == cleared, (actual, cleared)
    assert "native receipts batches=5 " in log
    assert "replays=3 verify_batches=3 verify_captures=11 verify_replays=2" in log
    assert "device receipts forward=40 decode=0 pd=0 dp=0 spill=0 restore=0 scrub=32" in log


def build_worker():
    manifest = HERE.parents[1] / "native/executor/Cargo.toml"
    output = subprocess.check_output([
        "cargo", "test", "--locked", "--manifest-path", manifest, "--features", "native-gpu",
        "--no-run", "--message-format=json-render-diagnostics",
    ])
    binary, = (item["executable"] for item in map(json.loads, output.splitlines())
               if item["reason"] == "compiler-artifact" and item["profile"]["test"]
               and item["target"]["name"] == "sgl_executor")
    return binary


def run_spec(binary, root, env, *, fail_readback=False):
    if fail_readback:
        env = dict(env, SGL_FAIL_READBACK="1")
    cmd = [binary, "--ignored", "--exact", TEST, "--nocapture"]
    with subprocess.Popen(cmd, env=env, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          bufsize=0) as proc:
        try:
            # libtest writes a banner before the worker announces its lane.
            while True:
                assert select.select([proc.stdout], [], [], 10)[0], "worker startup timeout"
                line = proc.stdout.readline()
                assert line, "worker did not announce a device lane"
                if b"DEVICE " in line:
                    port = int(line.split(b"DEVICE ")[1])
                    break
            with socket.create_connection(("127.0.0.1", port), timeout=10) as link:
                with link.makefile("rb") as replies:
                    if fail_readback:
                        link.sendall(words(0x53504331, 256, 16, 8))
                        assert replies.read(4) == b"SPC1"
                        # Position and slot zero make the fingerprint equal to the token.
                        row = struct.pack("<QQIII", 1, 1, 0, 1, 1) + words(0, 150123)
                        link.sendall(words(1, 0) + row)
                        assert replies.read(1) == b"", "failed launch published a receipt"
                    else:
                        cleared = exchange(link, replies)
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            log = proc.stderr.read().decode()
            if proc.returncode and not fail_readback:
                print(log, file=sys.stderr)
    if fail_readback:
        assert proc.returncode > 0 and "cuMemcpyDtoHAsync failed with status 42" in log, log
        # A destructor draining the stream after the worker retired is too late.
        assert (log.index("mock readback queued") < log.index("mock readback drained")
                < log.index("native receipts batches=0 ")), log
        assert "device receipts forward=0 " in log, log
        print("Failed native readback drained before teardown with no acknowledgement.")
        return
    assert proc.returncode == 0, proc.returncode
    check_log(log, cleared)
    print("Native CPU ABI passed: 40-prediction replay after scratch growth, mixed gather,"
          " decode, 32 physical slots cleared in 56 planes.")


def run(binary, root):
    mac = sys.platform == "darwin"
    flags = ["-dynamiclib"] if mac else ["-shared", "-fPIC"]
    driver = root / "libcuda.so.1"
    subprocess.run(["cc", *flags, "-std=c11", HERE / "driver.c", "-o", driver], check=True)
    for name in ("libnvrtc.so.12", "libcublas.so.12"):
        (root / name).symlink_to(driver)
    env = dict(os.environ, SGL_NATIVE_ABI="spec")
    key = "DYLD_LIBRARY_PATH" if mac else "LD_LIBRARY_PATH"
    env[key] = os.pathsep.join(filter(None, [str(root), env.get(key)]))
    run_spec(binary, root, env)
    run_spec(binary, root, env, fail_readback=True)

    result = subprocess.run(
        [binary, "--ignored", "--exact", STORAGE_TEST, "--nocapture"],
        env=dict(env, SGL_NATIVE_ABI="tier"), cwd=root, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0 and "1 passed" in result.stdout, result.stdout + result.stderr
    assert "mock tier released" in result.stderr, result.stderr
    assert "spill=2 restore=2 scrub=0" in result.stderr, result.stderr
    print("Native storage passed: format 2, spill and restore, peer snapshots, partial KV ranges.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions are required")
    with tempfile.TemporaryDirectory() as tmp:
        run(build_worker(), Path(tmp))
