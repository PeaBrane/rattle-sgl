"""Single-device native acceptance through the checked host, or a CPU mock preflight."""

import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import select
import subprocess
from tempfile import TemporaryFile
import traceback

from tests import reactor
from tests.device_parity import watch_reply
from tests.native_device import MODES, device_ports
from tests.reactor_worker import sample


LIMIT = 20
COUNT_LIMIT = 12


def prompts(model):
    # Repeating the suffix ", " suggests a previous number. A successful
    # generation must reject a draft independently of the Stop below.
    counting = "1, 2, 3, 4, 5, 6, 7, 8, 9, 10,"
    # Nine whole pages and one token. On a warm hit the *first* launch
    # therefore verifies a singleton decode row with a repeated suffix.
    if model == "mock":
        pattern = [97, 98, 99] * 48
        # Make the first draft agree with the independent checksum oracle.
        repeated = next([i, *pattern] for i in range(65521)
                        if reactor.expected_tokens([i, *pattern], 1) == [pattern[0]])
        return repeated, list(counting.encode())
    vocab = json.loads((Path(model) / "tokenizer.json").read_bytes())["model"]["vocab"]
    colors = [vocab["Ġ" + word] for word in ("red", "blue", "green")]
    return [colors[-1], *colors * 48], [vocab[c] for c in counting.replace(" ", "Ġ")]


@contextmanager
def process(arm, name, command):
    record = arm[name] = {"command": command}
    with TemporaryFile() as log, subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, bufsize=0,
    ) as proc:
        try:
            yield proc
            assert proc.wait(timeout=20) == 0, (name, proc.returncode)
        finally:
            if proc.poll() is None:
                proc.kill()
            record["exit"] = proc.wait(timeout=20)
            log.seek(0)
            record["stderr"] = log.read().decode(errors="replace")


@contextmanager
def server(args, mode, arm):
    flag, lanes = MODES[mode]
    command = [args.worker, "--mode", mode, "--model", args.model]
    if args.model != "mock":
        command.extend(["--backend", "native"])
    with process(arm, "worker", command) as worker:
        ports = device_ports(worker, lanes)
        # Gate the verify reply for spec, or the CPU-to-GPU copy for tier.
        relay = nullcontext() if mode == "compute" else watch_reply(ports, lanes - 1)
        with relay as gate:
            host = [args.binary, flag, "0", *map(str, ports), "--kv-events"]
            with process(arm, "host", host) as checked:
                assert select.select([checked.stdout], [], [], 500)[0], "host startup timeout"
                port = reactor.listen_port(checked.stdout)
                yield port, gate
                assert reactor.request_json(port, "POST", "/drain", status=202) == {"draining": True}


def drop(port):
    assert reactor.request_json(port, "POST", "/drop_gpu") == {"dropped": True}
    assert reactor.request_json(port, "GET", "/cache") == []


def exercise(port, gate, mode, arm, prompt, counting, oracle):
    tier = mode == "tier"
    requests = arm["requests"] = []

    def idle():
        state = reactor.wait_metrics(port, **reactor.IDLE, **({"dma": 0} if tier else {}))
        assert state["stale"] == 0 and state["terminals"] == len(requests), state
        assert state["cancelled"] == sum(r["case"] == "stop" for r in requests), state
        return state

    def run(case, tokens=prompt, limit=LIMIT):
        row = {"case": case, "rid": len(requests) + 1, "limit": limit}
        requests.append(row)
        if case == "stop":
            with gate.pause(), reactor.generate(port, row["rid"], tokens, limit) as stream:
                gate.wait()
                reactor.cancel(port, row["rid"], stream)
                held = row["held"] = reactor.request_json(port, "GET", "/metrics")
                assert held["active"] == held["inflight"] == held["cancelled"] == 1, held
                assert held["pinned"] > 0 and (not tier or held["dma"] == 1), held
        else:
            row["tokens"] = sample(port, row["rid"], tokens, limit)
            if case != "overwrite":
                key = "counting" if case == "reject" else "repeated"
                if mode == "compute":
                    oracle.setdefault(key, row["tokens"])
                row["matches_compute"] = row["tokens"] == oracle[key]
                if case in ("restore", "recached", "recovery"):
                    row["matches_cold"] = row["tokens"] == requests[0]["tokens"]
        row["after"] = idle()
        return row["after"]

    cold = run("cold")
    assert cold["hits"] == 0, cold
    generated = requests[0]["tokens"]
    reactor.check_prefix_cache(port, (prompt + generated[:-1])[:160])
    if mode == "compute":
        run("reject", counting, COUNT_LIMIT)
        return

    if tier:
        assert cold["spills"] == cold["cpu_cached"] == 10 and cold["restores"] == 0, cold
        drop(port)
        # Reuse the GPU slots with unrelated contents before requesting a restore.
        overwritten = run("overwrite", prompt[::-1], 1)
        assert overwritten["spills"] == 19 and overwritten["restores"] == 0, overwritten
        drop(port)
        stopped = run("stop")
        assert stopped["restores"] == 0 and reactor.request_json(port, "GET", "/cache") == [], stopped
        restored = run("restore")
        assert restored["restores"] == 9 and restored["hits"] == 0, restored
        reactor.check_prefix_cache(port, (prompt + generated[:-1])[:160])
        warm = run("recached")
        assert warm["hits"] == 144 and warm["restores"] == 9 and warm["spills"] == 19, warm
    else:
        assert cold["spec_rounds"] > 0 and 0 < cold["spec_accepted"] <= cold["spec_proposed"], cold
        rejected = run("reject", counting, COUNT_LIMIT)
        proposed = rejected["spec_proposed"] - cold["spec_proposed"]
        accepted = rejected["spec_accepted"] - cold["spec_accepted"]
        assert proposed > accepted >= 0, (cold, rejected)
        stopped = run("stop")
        assert stopped["spec_rounds"] == rejected["spec_rounds"] + 1, stopped
        assert stopped["spec_accepted"] == rejected["spec_accepted"], stopped
        warm = run("recovery")
        assert warm["hits"] == 288 and warm["spec_accepted"] > rejected["spec_accepted"], warm


def receipts(mode, arm):
    lines = arm["worker"]["stderr"].splitlines()
    for kind in ("native", "device"):
        prefix = kind + " receipts "
        line, = [line for line in lines if line.startswith(prefix)]
        pairs = (field.split("=") for field in line.removeprefix(prefix).split())
        arm[kind] = {key: int(value) for key, value in pairs}
    native, device = arm["native"], arm["device"]
    assert all(native[k] > 0 for k in ("batches", "kernels", "gemms", "captures", "replays")), native
    assert device["forward"] > 0, device
    final = arm["requests"][-1]["after"]
    if mode == "spec":
        assert native["verify_batches"] == final["spec_rounds"], (native, final)
        assert native["verify_captures"] == 11 and final["spec_rescrubs"] == 0, (native, final)
        # Stop holds the verification reply with one pending input. Scrub
        # that input as well as all unaccepted drafts across the requests.
        assert device["scrub"] == final["spec_proposed"] - final["spec_accepted"] + 1, (device, final)
        assert 0 < native["verify_replays"] <= native["verify_batches"], native
    elif mode == "tier":
        # The cancelled copy completed physically but was never published.
        assert device["spill"] == final["spills"], (device, final)
        assert device["restore"] == final["restores"] + 1, (device, final)


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.binary, args.worker = str(Path(args.binary).resolve()), str(Path(args.worker).resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"model": args.model, "arms": {}, "passed": False}
    try:
        prompt, counting = prompts(args.model)
        report.update(prompt=prompt, counting=counting)
        oracle = {}
        if args.model == "mock":
            oracle["repeated"] = reactor.expected_tokens(prompt, LIMIT)
            oracle["counting"] = reactor.expected_tokens(counting, COUNT_LIMIT)
        for mode in ("compute", "spec", "tier"):
            arm = report["arms"][mode] = {}
            try:
                with server(args, mode, arm) as (port, gate):
                    exercise(port, gate, mode, arm, prompt, counting, oracle)
                if args.model != "mock":
                    receipts(mode, arm)
                # Finish the restore and receipt checks even when prefill
                # chunking changes a greedy token relative to compute.
                mismatches = [r["case"] for r in arm["requests"]
                              if not r.get("matches_compute", True) or not r.get("matches_cold", True)]
                assert not mismatches, mismatches
            except Exception:
                arm["error"] = traceback.format_exc()
                if mode == "compute":
                    raise
            finally:
                args.out.write_text(json.dumps(report, indent=2) + "\n")
        failures = {name: arm["error"] for name, arm in report["arms"].items() if "error" in arm}
        assert not failures, failures
        report["passed"] = True
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
