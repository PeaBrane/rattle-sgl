"""Replay the turn pipe one flushed reply at a time. Each scenario gets a fresh process."""

import argparse
import asyncio


# (epoch opcode value, accepted epoch phase). A rejected event must leave the
# next valid event usable, even when both events refer to the same slot.
STEER_STOP = [
    ("1 1 1", "1 1 1"),
    ("1 2 3", "1 1 2"),  # Three calls in flight. Slot 2 returns first.
    ("1 3 2", "1 1 2"),
    ("1 3 2", "0 1 2"),
    ("1 3 3", "0 1 2"),
    ("1 4 0", "0 1 2"),
    ("1 6 0", "1 1 4"),  # Fence both outstanding calls before replacement.
    ("1 3 0", "0 1 4"),
    ("1 6 0", "0 1 4"),
    ("2 1 1", "0 1 4"),
    ("1 8 0", "1 2 0"),
    ("2 1 1", "1 2 1"),
    ("2 2 2", "1 2 2"),
    ("1 3 1", "0 2 2"),  # Old return cannot satisfy the new slot 1.
    ("2 3 0", "1 2 2"),
    ("2 3 1", "1 2 3"),
    ("2 4 0", "1 2 3"),
    ("2 9 0", "0 2 3"),  # Visible answer already started.
    ("2 6 0", "1 2 4"),
    ("2 4 0", "0 2 4"),
    ("2 5 0", "0 2 4"),
    ("1 8 0", "0 2 4"),
    ("2 8 0", "1 3 0"),
    ("3 1 0", "1 3 3"),
    ("2 4 0", "0 3 3"),
    ("2 5 0", "0 3 3"),
    ("3 4 0", "1 3 3"),
    ("3 7 0", "1 3 5"),
    ("3 4 0", "0 3 5"),
    ("3 5 0", "0 3 5"),
    ("3 10 0", "0 3 5"),
    ("3 7 0", "0 3 5"),
    ("3 8 0", "1 3 6"),
    ("3 8 0", "0 3 6"),
    ("3 1 0", "0 3 6"),
]

TWO_BATCHES = [
    ("1 1 1", "1 1 1"),
    ("1 2 5", "0 1 1"),
    ("1 2 2", "1 1 2"),
    ("1 3 4", "0 1 2"),
    ("1 3 1", "1 1 2"),
    ("1 9 0", "0 1 2"),
    ("1 3 0", "1 1 3"),
    ("1 9 0", "1 1 1"),
    ("1 2 4", "1 1 2"),
    ("1 3 0", "0 1 2"),  # IDs start at 4 despite the short first batch.
    ("1 3 1", "0 1 2"),
    ("1 3 8", "0 1 2"),
    ("1 3 7", "1 1 2"),
    ("1 3 5", "1 1 2"),
    ("1 3 5", "0 1 2"),
    ("1 3 6", "1 1 2"),
    ("1 4 0", "0 1 2"),
    ("1 3 4", "1 1 3"),
    ("1 9 0", "0 1 3"),
    ("1 4 0", "1 1 3"),
    ("1 5 0", "1 1 6"),
    ("1 4 0", "0 1 6"),
    ("1 5 0", "0 1 6"),
]

STEER_LIMIT = [
    event
    for e in (1, 2, 3)
    for event in (
        (f"{e} 1 1", f"1 {e} 1"),
        (f"{e} 6 0", f"1 {e} 4"),
        (f"{e} 8 0", f"1 {e+1} 0"),
    )
] + [
    ("4 1 1", "1 4 1"),
    ("4 6 0", "0 4 1"),
    ("4 2 0", "1 4 3"),
    ("4 9 0", "0 4 3"),
    ("4 10 0", "1 4 6"),
    ("4 4 0", "0 4 6"),
]

STOP_DURING_STEER = [
    ("1 1 0", "1 1 3"),
    ("1 6 0", "1 1 4"),
    ("1 7 0", "1 1 5"),
    ("1 8 0", "1 1 6"),
    ("2 1 0", "0 1 6"),
]

BAD_FRAMES = [
    (line, "0 1 0")
    for line in ("", "1 1", "1 1 +0", "1 1 256", "1 1 0 0", "0" * 64 + "1 1 0")
] + [("1 1 0", "1 1 3"), ("1 4 1", "0 1 3"), ("1 5 0", "1 1 6")]


async def replay(binary, name, frames):
    proc = await asyncio.create_subprocess_exec(
        binary, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=64
    )
    try:
        async with asyncio.timeout(10):
            for i, (command, expected) in enumerate(frames, 1):
                proc.stdin.write(f"{command}\n".encode("ascii"))
                await proc.stdin.drain()
                reply = await proc.stdout.readline()
                if reply != f"{expected}\n".encode("ascii"):
                    raise AssertionError(f"{name}[{i}] {command!r}: expected {expected}, got {reply!r}")
            proc.stdin.close()
            extra = await proc.stdout.readline()
            status = await proc.wait()
            if extra or status:
                raise AssertionError(f"{name}: unexpected output {extra!r}, exit {status}")
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def main(binary):
    scenarios = {
        "steer and stop": STEER_STOP,
        "fresh two batches": TWO_BATCHES,
        "steer limit": STEER_LIMIT,
        "stop during steer": STOP_DURING_STEER,
        "bad frames": BAD_FRAMES,
    }
    for name, frames in scenarios.items():
        await replay(binary, name, frames)
    print(f"agent replay: {len(scenarios)} turns, {sum(map(len, scenarios.values()))} replies")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    asyncio.run(main(parser.parse_args().binary))
