"""Linux host resource samples for disjoint, long-lived engine process trees.

The endpoints cannot detect descendants born and reaped entirely between
samples. CPU includes all threads, excluding waited-for child time. Memory is
the ending resident footprint, not peak memory or GPU allocation. RSS counts
shared pages repeatedly. PSS and private memory require mapping accounting.
"""

from collections import defaultdict
import os
from pathlib import Path
import time


_PROC = Path("/proc")
_MEMORY = ("pss", "private", "rss")
_CAPS = ("tree", "cpu", *_MEMORY)


def _sysconf(key):
    try:
        value = os.sysconf(key)
    except (OSError, ValueError):
        return None
    return value if value > 0 else None


def _counter(fields, index):
    if index < len(fields) and fields[index].isdigit():
        return int(fields[index])
    return None


def _scan(roots):
    table = {}
    children = defaultdict(list)
    for entry in _PROC.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            data = (entry / "stat").read_bytes()
        except (FileNotFoundError, ProcessLookupError):
            continue
        # comm may contain whitespace, newlines, invalid UTF-8 or a closing ')'.
        head, end, rest = data.rpartition(b")")
        pid = int(entry.name)
        fields = rest.split()  # starts at field 3 (state)
        ppid = _counter(fields, 1)
        if not end or not head.startswith(f"{pid} (".encode()) or ppid is None:
            raise ValueError("unreadable pid or parent")
        children[ppid].append(pid)
        table[pid] = {
            "pid": pid, "ppid": ppid, "start_ticks": _counter(fields, 19),
            "utime": _counter(fields, 11), "stime": _counter(fields, 12),
            "rss_pages": _counter(fields, 21), "dead": fields[0] in (b"Z", b"X", b"x"),
        }

    selected = {}
    for role, root in roots.items():
        pending = [root]
        while pending:
            pid = pending.pop()
            row = table.get(pid)
            if row is None or row["dead"] or not row["start_ticks"]:
                raise ValueError("missing process, dead process or unavailable start time")
            if pid in selected:
                raise ValueError("overlapping trees or cyclic ancestry")
            selected[pid] = dict(row, role=role)
            pending.extend(children[pid])
    return [selected[pid] for pid in sorted(selected)]


def _identity(rows):
    return [(p["role"], p["pid"], p["ppid"], p["start_ticks"]) for p in rows]


def _mapping(file):
    # Full smaps must supply a counter for every mapping before we sum it.
    keys = (b"Rss:", b"Pss:", b"Private_Clean:", b"Private_Dirty:")
    values = dict.fromkeys(keys, 0)
    seen = set()
    started = False
    with file.open("rb") as lines:
        for line in lines:
            if line.startswith(keys):
                fields = line.split()
                key = fields[0]
                if key not in values:
                    continue
                if key in seen or len(fields) != 3 or fields[2] != b"kB" or not fields[1].isdigit():
                    del values[key]
                    continue
                values[key] += int(fields[1]) * 1024
                seen.add(key)
            elif line[:1] in b"0123456789abcdefABCDEF" and b"-" in line.split(None, 1)[0]:
                if started:
                    values = {k: v for k, v in values.items() if k in seen}
                seen.clear()
                started = True
    return {k: v for k, v in values.items() if k in seen}


def _memory(row, page_size):
    directory = _PROC / str(row["pid"])
    values = {}
    source = None
    for name in ("smaps_rollup", "smaps"):
        try:
            mapped = _mapping(directory / name)
        except OSError:
            continue
        if mapped.get(b"Rss:"):
            source = name
        values.update(mapped)
        if len(values) == 4:
            break
    private = None
    if b"Private_Clean:" in values and b"Private_Dirty:" in values:
        private = values[b"Private_Clean:"] + values[b"Private_Dirty:"]
    rss = values.get(b"Rss:")
    if not rss and page_size and row["rss_pages"]:
        rss = page_size * row["rss_pages"]
        source = "stat"
    if not rss:
        try:
            with (directory / "status").open("rb") as lines:
                for line in lines:
                    if line.startswith(b"VmRSS:"):
                        fields = line.split()
                        if len(fields) == 3 and fields[1].isdigit() and fields[2] == b"kB":
                            rss = int(fields[1]) * 1024
                            source = "status"
                        break
        except OSError:
            pass
    return dict(pss_bytes=values.get(b"Pss:"), private_bytes=private, rss_bytes=rss,
                rss_source=source)


def snapshot(roots: dict[str, int], *, opening=False) -> dict:
    """Sample an engine. Use distinct non-nested root PIDs for each role."""
    if not roots or any(
        not isinstance(role, str) or not role or type(pid) is not int or pid <= 0
        for role, pid in roots.items()
    ):
        raise ValueError("expected positive engine root PIDs")
    ticks = _sysconf("SC_CLK_TCK")
    page_size = _sysconf("SC_PAGE_SIZE")
    valid = dict.fromkeys(_CAPS, False)
    limits = []
    result = dict(roots=dict(roots), ticks_per_second=ticks, valid=valid, limits=limits,
                  processes=[], monotonic_ns=time.monotonic_ns(), boundary="open" if opening else "close")
    try:
        rows = _scan(roots)
        # Bound the entire read, including a delay before the last /proc/stat.
        result["monotonic_ns"] = time.monotonic_ns()
        for row in rows:
            row.update(_memory(row, page_size))
        second_ns = time.monotonic_ns()
        second = _scan(roots)
        if _identity(rows) != _identity(second):
            raise ValueError("process tree changed during sample")
        # Keep the expensive smaps walk outside both CPU sample boundaries.
        if opening:
            result["monotonic_ns"] = second_ns
            for row, current in zip(rows, second, strict=True):
                row.update(utime=current["utime"], stime=current["stime"])
    except (OSError, ValueError) as exc:
        limits.append("procfs scan failed" if isinstance(exc, OSError) else str(exc))
        return result

    result["processes"] = rows
    valid["tree"] = True
    cpu = [p[key] for p in rows for key in ("utime", "stime")]
    valid["cpu"] = bool(ticks and None not in cpu and any(cpu))
    for name in _MEMORY:
        values = [p[name + "_bytes"] for p in rows]
        valid[name] = None not in values and any(values)
    for metric, ok in valid.items():
        if not ok:
            limits.append(f"{metric} unavailable or zero")
    return result


def delta(before: dict, after: dict, count: int) -> dict:
    """Compute host CPU per completed request and end-of-window MiB by role."""
    if type(count) is not int or count <= 0:
        raise ValueError("expected positive request count")
    old, new = before["processes"], after["processes"]
    limits = list(dict.fromkeys(before["limits"] + after["limits"]))
    valid = {k: before["valid"][k] and after["valid"][k] for k in _CAPS}
    if before["roots"] != after["roots"] or _identity(old) != _identity(new):
        valid["tree"] = False
        limits.append("root, membership, parent or start time changed")
    if not valid["tree"]:
        valid = dict.fromkeys(_CAPS, False)
    ticks = before["ticks_per_second"]
    costs = []
    if valid["cpu"]:
        if ticks != after["ticks_per_second"]:
            valid["cpu"] = False
            limits.append("clock tick rate changed")
        else:
            for a, b in zip(old, new):
                user, system = b["utime"] - a["utime"], b["stime"] - a["stime"]
                costs.append(user + system)
                if min(user, system) < 0:
                    valid["cpu"] = False
                    limits.append("cpu counter decreased")
                    break
            if not any(costs):
                valid["cpu"] = False
                limits.append("cpu counters did not advance")

    def metrics(indices):
        cpu_ms = None
        if valid["cpu"]:
            cpu_ms = sum(costs[i] for i in indices) * 1000 / (ticks * count)
        data = dict(cpu_ms_per_request=cpu_ms, process_count=len(indices))
        for name in _MEMORY:
            size = sum(new[i][name + "_bytes"] for i in indices) if valid[name] else None
            data[name + "_mib"] = None if size is None else size / (1024 * 1024)
        return data

    roles = {role: metrics([i for i, p in enumerate(new) if p["role"] == role])
             for role in after["roots"]}
    return dict(**metrics(range(len(new))), roles=roles, valid=valid, limits=limits)
