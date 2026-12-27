"""Force CPU eviction and race identical cold writers through the three-lane worker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import select
import sys

from tests import reactor
from tests.reactor_worker import child, sample


def exercise(port):
    prompts = [[2000 + i, *range(1, 1024)] for i in range(12)]
    reports = []

    def check(rid, prompt):
        expected = reactor.expected_tokens(prompt, 8)
        actual = sample(port, rid, prompt, 8)
        assert actual == expected, (rid, actual, expected)

    def checkpoint(count, **expected):
        stats = reactor.wait_metrics(port, **reactor.IDLE, dma=0, terminals=count)
        assert stats["stale"] == stats["cancelled"] == 0 and stats["cpu_cached"] <= 512, stats
        assert all(stats[key] == value for key, value in expected.items()), (stats, expected)
        reports.append(stats)
        assert reactor.request_json(port, "POST", "/drop_gpu") == {"dropped": True}

    # Nine independent 64-page prompts displace the first from the 512-slot pool.
    for i in range(9):
        check(i + 1, prompts[i])
    checkpoint(9, spills=576, cpu_cached=512, restores=0)
    check(10, prompts[0])
    checkpoint(10, spills=640, cpu_cached=512, restores=0)
    check(11, prompts[8])
    checkpoint(11, spills=640, cpu_cached=512, restores=63)

    with ThreadPoolExecutor(max_workers=8) as clients:
        for batch, indices in enumerate(([9] * 8, [9] * 8, [8, 10, 8, 10, 9, 11, 9, 0])):
            first = 12 + batch * 8
            tasks = [clients.submit(check, first + j, prompts[i][:513]) for j, i in enumerate(indices)]
            for task in tasks:
                task.result()
            checkpoint(first + 7)
    assert reports[3]["spills"] == 672, reports[3]
    assert reports[4]["spills"] == 672 and reports[4]["restores"] > reports[3]["restores"], reports[4]
    return reports


def run(binary):
    with child(sys.executable, "-B", "-m", "serving.tier_device", "--model", "mock") as worker:
        assert select.select([worker.stdout], [], [], reactor.TIMEOUT)[0], "tier worker startup timeout"
        tag, *ports = worker.stdout.readline(128).decode("ascii").split()
        assert tag == "DEVICE" and len(ports) == 3
        with child(binary, "--serve-hicache", "0", *ports) as host:
            port = reactor.listen_port(host.stdout)
            reports = exercise(port)
            reactor.request_json(port, "POST", "/drain", status=202)
    print(json.dumps(reports, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    run(parser.parse_args().binary.resolve())
