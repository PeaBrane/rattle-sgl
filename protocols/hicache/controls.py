"""Materialize one deliberate proof regression in an external scratch crate."""

import argparse
from pathlib import Path


MUTATIONS = {
    "dma": ("if key == 0 || p.key != key || p.ticket != 0 || p.readers != 0 {",
            "if key == 0 || p.key != key || p.readers != 0 {"),
    "stale": (" || dst.generation != dest_generation", ""),
    "partial": ("dst.ticket = *serial;", "dst.ticket = *serial;\n    dst.key = key;"),
    "contract": ("(dst.new.key ≡ cond success key 0)", "(dst.new.key ≡ key)"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("variant", choices=(*MUTATIONS, "clean"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    target = args.scratch.resolve()
    if target.is_relative_to(root):
        parser.error("choose scratch space outside the crate")
    target.mkdir(parents=True)
    for name in ("BUILD.bazel", "src/main.rt", "proofs/Lib.antt", "src/page.rt"):
        out = target / name
        out.parent.mkdir(parents=True, exist_ok=True)
        data = (root / name).read_text()
        if name == "src/page.rt" and args.variant != "clean":
            old, new = MUTATIONS[args.variant]
            if data.count(old) != 1:
                raise RuntimeError("mutation no longer targets one site")
            data = data.replace(old, new)
        out.write_text(data)


if __name__ == "__main__":
    main()
