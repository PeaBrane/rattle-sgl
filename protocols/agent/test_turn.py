"""Replay the turn pipe one flushed reply at a time. Each scenario gets a fresh process."""

import argparse
import asyncio


# (epoch opcode value, A current_epoch action). A refused event must leave the
# next valid event usable, even when both events refer to the same slot.
STEER_STOP = [
    ("1 1 1", "A 1 1"),
    ("1 2 3", "A 1 2"),  # Three calls in flight. Slot 2 returns first.
    ("1 3 2", "A 1 8"),
    ("1 3 2", "A 1 0"),
    ("1 3 3", "A 1 0"),
    ("1 4 0", "A 1 0"),
    ("1 6 0", "A 1 4"),  # Fence both outstanding calls before replacement.
    ("1 3 0", "A 1 0"),
    ("1 6 0", "A 1 0"),
    ("2 1 2", "A 1 0"),
    ("1 8 0", "A 2 1"),  # Replacement starts planning with the saved cap.
    ("2 1 2", "A 2 0"),
    ("1 2 2", "A 2 0"),
    ("2 2 2", "A 2 2"),
    ("1 3 1", "A 2 0"),  # Old return cannot satisfy the new slot 1.
    ("2 3 0", "A 2 8"),
    ("2 3 1", "A 2 3"),  # The one-round cap survives the replacement.
    ("2 4 0", "A 2 7"),
    ("2 9 0", "A 2 0"),
    ("2 6 0", "A 2 4"),
    ("2 4 0", "A 2 0"),
    ("2 5 0", "A 2 0"),
    ("1 8 0", "A 2 0"),
    ("2 8 0", "A 3 1"),
    ("3 2 0", "A 3 3"),
    ("2 4 0", "A 3 0"),
    ("2 5 0", "A 3 0"),
    ("3 4 0", "A 3 7"),
    ("3 7 0", "A 3 5"),
    ("3 4 0", "A 3 0"),
    ("3 5 0", "A 3 0"),
    ("3 10 0", "A 3 0"),
    ("3 7 0", "A 3 0"),
    ("3 8 0", "A 3 11"),
    ("3 8 0", "A 3 0"),
    ("3 1 0", "A 3 0"),
]

TWO_BATCHES = [
    ("1 1 2", "A 1 1"),
    ("1 9 1", "A 1 0"),
    ("1 2 5", "A 1 0"),
    ("1 2 2", "A 1 2"),
    ("1 3 4", "A 1 0"),
    ("1 3 1", "A 1 8"),
    ("1 9 0", "A 1 0"),
    ("1 3 0", "A 1 9"),  # The last receipt requests Plan2 immediately.
    ("1 3 0", "A 1 0"),
    ("1 2 4", "A 1 0"),
    ("1 9 5", "A 1 0"),
    ("1 9 4", "A 1 12"),
    ("1 3 0", "A 1 0"),  # IDs start at 4 despite the short first batch.
    ("1 3 1", "A 1 0"),
    ("1 3 8", "A 1 0"),
    ("1 3 7", "A 1 8"),
    ("1 3 5", "A 1 8"),
    ("1 3 5", "A 1 0"),
    ("1 3 6", "A 1 8"),
    ("1 4 0", "A 1 0"),
    ("1 3 4", "A 1 3"),
    ("1 9 0", "A 1 0"),
    ("1 4 0", "A 1 7"),
    ("1 5 0", "A 1 6"),
    ("1 4 0", "A 1 0"),
    ("1 5 0", "A 1 0"),
]

STEER_LIMIT = [("1 1 2", "A 1 1")] + [
    event
    for e in (1, 2, 3)
    for event in (
        (f"{e} 6 0", f"A {e} 4"),
        (f"{e} 8 0", f"A {e + 1} 1"),
    )
] + [
    ("4 6 0", "A 4 0"),
    ("4 2 1", "A 4 2"),
    ("4 3 0", "A 4 9"),  # The two-round cap survives all three replacements.
    ("4 9 0", "A 4 3"),
    ("4 10 0", "A 4 10"),
    ("4 4 0", "A 4 0"),
]

EMPTY_FIRST_PLAN = [
    ("1 1 2", "A 1 1"),
    ("1 2 0", "A 1 3"),
    ("1 9 0", "A 1 0"),
    ("1 5 0", "A 1 6"),  # An empty answer may commit before a visible delta.
]

STOP_DURING_STEER = [
    ("1 1 0", "A 1 3"),
    ("1 6 0", "A 1 4"),
    ("1 8 0", "A 2 3"),  # A replacement with tools off goes straight to Answer.
    ("2 6 0", "A 2 4"),
    ("2 7 0", "A 2 5"),
    ("2 8 0", "A 2 11"),
    ("3 1 0", "A 2 0"),
]

REASONING = [
    ("1 1 1", "A 1 1"),
    ("1 11 0", "A 1 0"),  # Planning is private.
    ("1 2 0", "A 1 3"),
    ("1 11 0", "A 1 7"),
    ("1 12 0", "A 1 7"),
    ("1 11 0", "A 1 0"),  # Even before the first visible byte.
    ("1 12 0", "A 1 0"),
    ("1 4 0", "A 1 7"),
    ("1 6 0", "A 1 4"),
    ("1 11 0", "A 1 0"),
    ("1 8 0", "A 2 1"),
    ("2 2 0", "A 2 3"),
    ("1 11 0", "A 2 0"),
    ("2 11 0", "A 2 7"),
    ("2 4 0", "A 2 7"),  # Content alone also seals reasoning.
    ("2 11 0", "A 2 0"),
    ("2 12 0", "A 2 0"),
    ("2 4 0", "A 2 7"),
    ("2 7 0", "A 2 5"),
    ("2 4 0", "A 2 0"),
    ("2 8 0", "A 2 11"),
]

BAD_FRAMES = [
    (line, "A 1 0")
    for line in ("", "1 1", "1 1 +0", "1 1 256", "1 1 0 0", "0" * 64 + "1 1 0")
] + [
    ("1 1 3", "A 1 0"),
    ("1 1 0", "A 1 3"),
    ("1 2 0", "A 1 0"),
    ("1 4 1", "A 1 0"),
    ("1 5 0", "A 1 6"),
]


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
        "empty first plan": EMPTY_FIRST_PLAN,
        "stop during steer": STOP_DURING_STEER,
        "reasoning": REASONING,
        "bad frames": BAD_FRAMES,
    }
    for name, frames in scenarios.items():
        await replay(binary, name, frames)
    print(f"agent replay: {len(scenarios)} turns, {sum(map(len, scenarios.values()))} replies")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    asyncio.run(main(parser.parse_args().binary))
