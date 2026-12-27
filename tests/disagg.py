"""Two CUDA devices required. python -m tests.disagg MODEL_DIR ./sgl ./pd"""

import json
import sys
from contextlib import closing
from pathlib import Path

import torch
from transformers import AutoTokenizer

from protocols.pd.client import Handoff, Op, Phase
from serving.disagg import Split
from serving.driver import Driver, Event
from serving.qwen import Qwen

PAGES = 48
WIDTH = 16
CHUNK = 32
LIMIT = 7


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def prefix(worker, row):
    """Read logical pages independently of the transport's slot gather."""
    with torch.cuda.device(worker.stream.device):
        pages = torch.tensor(row.pages, device="cuda")
        planes = [kv.index_select(0, pages) for layer in worker.layers for kv in layer.cache]
        return torch.stack(planes).flatten(1, 2)[:, :row.start].cpu().view(torch.int16)


class CheckedWorker(Qwen):
    def __init__(self, model, reference):
        super().__init__(model, PAGES, WIDTH)
        self.reference = reference
        self.rows = []

    def forward(self, rows):
        row, = rows
        if not self.rows and row.start:
            require(torch.equal(prefix(self, row), prefix(self.reference, row)),
                    f"KV mismatch at {row.start} on {self.stream.device}")
        actual = super().forward(rows)
        with torch.cuda.device(self.reference.stream.device):
            expected = self.reference.forward(rows)
        require(actual == expected, f"ticket {row.ticket} returned {actual}, expected {expected}")
        self.rows.append((row, actual[0]))
        return actual


class Probe:
    """Delay a previous generation's messages into the next transfer."""

    def __init__(self, protocol, scheduler):
        self.protocol = protocol
        self.scheduler = scheduler
        self.previous = None
        self.stale = 0
        self.fence = None
        self.phases = []
        self.cancel_pending = False

    def cancel(self, fence):
        self.fence = fence
        return True

    def step(self, op, key):
        if op == Op.COPIED and self.fence is not None:
            require(self.fence.query(), "cancellation acknowledged before DMA drained")
            require(self.scheduler.stats()["pinned"] > 0, "scheduler released before copy ACK")
            self.fence = None
        result = self.protocol.step(op, key)
        self.phases.append(result.phase.name)
        if op == Op.CANCEL and self.fence is not None:
            self.cancel_pending = not self.fence.query()
            require(self.cancel_pending, "DMA finished before cancellation, test inconclusive")
        if op == Op.BEGIN and self.previous is not None:
            for late in (Op.COPIED, Op.INSTALL, Op.DONE):
                rejected = self.protocol.step(late, self.previous)
                require(rejected.key == key and rejected.phase == Phase.COPYING
                        and not any((rejected.changed, rejected.grant,
                                     rejected.release_src, rejected.release_dst)),
                        f"stale {late.name} affected current generation")
                self.stale += 1
        if result.phase == Phase.RETIRED:
            self.previous = key
        return result


def check_stream(split, probe, prompt):
    prefill, decode = split.prefill, split.decode
    driver = split.scheduler
    events = []
    reports = []

    def run(name, stop, phases, committed=0, forwards=0):
        prefill.rows.clear()
        decode.rows.clear()
        probe.phases.clear()
        events.clear()
        result = split.generate(1, prompt, LIMIT, emit=events.append, stopped=stop)
        require(probe.phases == phases, f"{name}: unexpected phases {probe.phases}")
        require(len(decode.rows) == forwards, f"{name}: wrong number of decode forwards")
        stats = driver.stats()
        require(not any(stats[k] for k in ("active", "waiting", "pinned", "committed")),
                f"{name}: leaked scheduler resources {stats}")
        ids = [t for _, t in prefill.rows[-1:] + decode.rows]
        expected = [Event(1, token, False, "") for token in ids[:committed]]
        if committed == LIMIT:
            require(result == ids, f"{name}: generation failed after stop")
            expected[-1] = Event(1, ids[-1], True, "length")
        else:
            require(result is None, f"{name}: stop ignored")
            expected.append(Event(1, None, True, "cancelled"))
        require(events == expected, f"{name}: unexpected output {events}")
        reports.append(dict(case=name, phases=phases, decode_rows=forwards,
                            committed=ids[:committed], reason=events[-1].reason))

    def at(phase):
        return lambda: probe.phases[-1:] == [phase]

    installed = ["COPYING", "READY", "DECODING"]
    drained = installed + ["DRAIN_DECODE", "RETIRED"]
    run("before_forward", lambda: True, [])
    require(not prefill.rows, "an already stopped request ran prefill")
    run("during_prefill", lambda: bool(prefill.rows), [])
    require(driver.lookup(prompt) == 0, "stopped chunk was published")
    run("copying", at("COPYING"), ["COPYING", "DRAIN_COPY", "RETIRED"])
    run("ready", at("READY"), ["COPYING", "READY", "RETIRED"])
    run("installed", at("DECODING"), drained)
    run("after_decode_forward", lambda: bool(decode.rows), drained, committed=1, forwards=1)
    run("after_decode_emit", lambda: len(events) == 2, drained, committed=2, forwards=1)
    require(driver.flush(), "streaming slot did not drain")
    run("recovery", lambda: False, installed + ["RETIRED"], committed=LIMIT, forwards=LIMIT - 1)
    require(len(prefill.rows) > 1, "recovery did not exercise intermediate chunks")
    return reports


@torch.inference_mode()
def check(model, binary, pd):
    require(torch.cuda.device_count() >= 2, "two CUDA devices required")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    with torch.cuda.device(0):
        reference = Qwen(model, PAGES, WIDTH)
        prefill = CheckedWorker(model, reference)
    with torch.cuda.device(1):
        decode = CheckedWorker(model, reference)

    def tokens(text, length):
        ids = tokenizer.encode(text * 64, add_special_tokens=False)
        require(len(ids) >= length, "short token fixture")
        return ids[:length]

    reports = []
    with closing(Driver(binary, PAGES, WIDTH, 1, CHUNK)) as driver, Handoff(pd) as protocol:
        probe = Probe(protocol, driver)
        split = Split(driver, probe, prefill, decode)

        def run(name, prompt, hit, cancel=False):
            prefill.rows.clear()
            decode.rows.clear()
            probe.phases.clear()
            result = split.generate(1, prompt, LIMIT, cancel_copy=probe.cancel if cancel else None)
            stats = driver.stats()
            require(not any(stats[k] for k in ("active", "waiting", "pinned", "committed")),
                    f"leaked scheduler resources: {stats}")
            require(prefill.rows[0][0].start == hit, f"wrong prefix hit for {name}")
            require([t for row, _ in prefill.rows for t in row.tokens] == prompt[hit:],
                    "prefill span mismatch")
            final, first = prefill.rows[-1]
            if cancel:
                require(result is None and not decode.rows, "cancelled request emitted or decoded")
                require(driver.lookup(prompt) == final.start, "cancelled suffix published")
                require(probe.phases == ["COPYING", "DRAIN_COPY", "RETIRED"], "wrong drain order")
            else:
                require(probe.phases == ["COPYING", "READY", "DECODING", "RETIRED"],
                        "wrong install order")
                require(len(result) == LIMIT and result == [first] + [t for _, t in decode.rows],
                        "wrong output commit order")
                require([row.tokens for row, _ in decode.rows] == [[t] for t in result[:-1]],
                        "wrong decode inputs")
                require(decode.rows[0][0].start == len(prompt), "decode cursor mismatch")
            reports.append(dict(case=name, tokens=result, prompt=len(prompt), hit=hit,
                                prefill_rows=len(prefill.rows), decode_rows=len(decode.rows),
                                phases=probe.phases.copy(), ticket=final.ticket, pages=final.pages))
            return result

        cold = tokens(" The quick brown fox jumps over the lazy dog.", 29)
        output = run("cold", cold, 0)
        run("fork", cold[:16] + tokens(" Monday Tuesday Wednesday", 13), 16)
        run("append", cold + output[:3] + tokens(" Continue the story.", 9), 32)
        long = tokens(" Red orange yellow green blue indigo violet black white.", 541)
        run("cancel", long, 0, cancel=True)
        run("reissue", long[:512] + tokens(" Short stories are fun.", 29), 512)
        require(set(reports[-2]["pages"][-2:]) == set(reports[-1]["pages"][-2:]),
                "did not reuse cancelled pages")
        require(probe.stale == 12 and probe.cancel_pending, "fault injection missing")
        require(driver.flush() and driver.stats()["free"] == PAGES, "pool failed to drain")
        streaming = check_stream(split, probe, tokens(" Softly falling snow covered the city.", 67))
        require(probe.stale == 30, "missing stale messages during stop or recovery")
        require(driver.flush() and driver.stats()["free"] == PAGES, "streaming leaked pages")

    for device in (0, 1):
        torch.cuda.synchronize(device)
    return dict(devices=[torch.cuda.get_device_name(i) for i in (0, 1)], cases=reports,
                streaming=streaming,
                stale_rejections=probe.stale, dma_pending_at_cancel=probe.cancel_pending,
                page_size=WIDTH, pages=PAGES, chunk=CHUNK)


if __name__ == "__main__":
    report = json.dumps(check(*sys.argv[1:]), indent=2)
    if Path("results").is_dir():
        Path("results/disagg.json").write_text(report + "\n")
    print(report, flush=True)
