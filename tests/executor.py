"""Resolve the Rust device used by loopback tests and benchmark launchers."""

import os
from pathlib import Path


def executor_path(worker=None):
    default = Path(__file__).resolve().parents[1] / "native/executor/target/release/sgl-executor"
    return Path(worker or os.environ.get("SGL_EXECUTOR") or default).resolve()


def executor_command(model, mode="compute", *, worker=None):
    return [str(executor_path(worker)), "--mode", mode, "--model", str(model)]
