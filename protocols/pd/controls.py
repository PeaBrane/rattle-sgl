"""Build the handoff in a fresh package and check four single-edit mutants."""

import argparse
import hashlib
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTROLS = {
    "cancel_copy": (
        "if p == COPYING { return DRAIN_COPY; }", "if p == COPYING { return RETIRED; }",
        "handoff-advance", "returns-then-p-eq1-2-clause-quiescent",
    ),
    "stale_ack": (
        "ng != g || nr != r || na != a", "ng != g || nr != r || na > a",
        "handoff-step", "returns-clause-stale",
    ),
    "repeat_install": (
        "next == DECODING && next != p", "next == DECODING",
        "handoff-step", "returns-clause-only_install",
    ),
    "unsafe_retry": (
        "na > 0 && na - 1 == a", "na > 0 && na - 1 <= a",
        "handoff-can_start", "returns-clause-eligible",
    ),
}


def mutant(original, label):
    before, after, _, _ = CONTROLS[label]
    if original.count(before) != 1:
        raise ValueError(f"ambiguous mutation site for {label}")
    return original.replace(before, after)


def verify_rejection(label, status, log):
    _, _, function, goal = CONTROLS[label]
    errors = re.findall(r"^error: (.*)$", log, re.MULTILINE)
    if (status != 1 or "error executing RattleTheorem command" not in log
            or len(errors) != 1 or not errors[0].startswith(f"`{function}` has goals ")
            or not re.search(rf"^ +goal {re.escape(goal)},", log, re.MULTILINE)):
        raise RuntimeError(f"expected a failed proof of {function} {goal} in {label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="scratch Rattle Bazel workspace")
    parser.add_argument("out", type=Path, help="new output directory")
    args = parser.parse_args()
    root = args.workspace.resolve(strict=True)
    if not (root / "build/rattle").is_file():
        parser.error("missing Rattle compiler in workspace")
    out = args.out.resolve()
    out.mkdir()
    package = root / "pilot/pd"
    package.mkdir(parents=True)
    for name in ("src", "proofs"):
        shutil.copytree(HERE / name, package / name)
    shutil.copyfile(HERE / "BUILD.bazel", package / "BUILD.bazel")
    source = package / "src/handoff.rt"
    original = source.read_text()
    binary = root / "bazel-bin/pilot/pd/sgl"

    def build(label):
        proc = subprocess.run(
            ["bazel", "build", r"--remote_download_regex=.*\.verdict$", "//pilot/pd:sgl"],
            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        (out / f"{label}.log").write_text(proc.stdout)
        (out / f"{label}.exit").write_text(f"{proc.returncode}\n")
        if label in CONTROLS:
            verify_rejection(label, proc.returncode, proc.stdout)
            return
        proc.check_returncode()
        data = binary.read_bytes()
        if not data or data != binary.with_suffix(".verdict").read_bytes():
            raise RuntimeError(f"bad verdict for {label}")
        return data

    baseline = build("baseline")
    try:
        for label in CONTROLS:
            source.write_text(mutant(original, label))
            build(label)
            print("rejected", label)
    finally:
        source.write_text(original)
    if baseline != build("restored"):
        raise RuntimeError("binary changed after restore")
    shutil.copy2(binary, out / "sgl")
    shutil.copy2(binary.with_suffix(".verdict"), out / "sgl.verdict")
    print("sha256", hashlib.sha256(baseline).hexdigest())


if __name__ == "__main__":
    main()
