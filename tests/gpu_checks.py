"""Shared verdict format for the synthetic architecture probes."""

from contextlib import contextmanager
import json


def require(ok, message):
    if not ok:
        raise AssertionError(message)


@contextmanager
def gpu_report(dest, report):
    try:
        yield
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
