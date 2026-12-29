"""Keep a shared prefix funded across a late Stop, eviction and a full-pool grant."""

import argparse
from contextlib import ExitStack
from pathlib import Path

from serving.driver import Mock
from serving.pd_device import MAGIC
from tests import reactor as http
from tests.pd_reactor import Lane, PAGES, WIDTH


def exercise(port, p, d, pd, *, backfill):
    with ExitStack() as streams:
        def prefill(rid, prompt, limit, shared=()):
            stream = streams.enter_context(http.generate(port, rid, prompt, limit))
            pages = list(shared)
            for start in range(len(shared) * WIDTH, len(prompt), 128):
                row = p.forward(rid, start, prompt[start:start + 128])
                assert row.pages[:len(pages)] == pages, row
                pages = row.pages
                p.complete(row)
                pd.complete(pd.transfer(row))
            first, = http.expected_tokens(prompt, 1)
            assert http.read_event(stream) == {"id": rid, "token": first}
            if limit == 1:
                http.finish(stream, rid, "length")
            return stream, pages, first

        seed = list(range(1000, 1160))
        _, warm, _ = prefill(1, seed, 1)
        prefix, shared = seed[:32], warm[:2]
        initial = [p.source.kv[page].copy() for page in shared]
        stopped, stopping_pages, first = prefill(2, prefix + [20] * 15, 18, shared)
        held = d.forward(2, 47, [first])
        assert held.pages == stopping_pages
        fork = prefix + [30] * 16
        survivor, survivor_pages, _ = prefill(3, fork, 2, shared)
        assert stopping_pages[-1] != survivor_pages[-1]
        http.wait_metrics(port, active=2, inflight=1, pinned=4, committed=6, hits=64)
        http.cancel(port, 2, stopped)

        # A third reader can finish while Stop still owes a device receipt.
        _, third, _ = prefill(4, prefix + [40], 1, shared)
        live = set(stopping_pages + survivor_pages)
        assert third[-1] not in live
        http.wait_metrics(port, active=2, inflight=1, pinned=4, committed=6,
                          hits=96, terminals=3, cancelled=1)

        # Each peer needs one more page on decode. The four prefill tables
        # consume 246 slots, evicting two dormant leaves before Stop settles.
        peers = {3: (survivor, fork, survivor_pages)}
        for rid, size in enumerate((1024, 1024, 1024, 864), 5):
            prompt = [100 * rid] * size
            stream, pages, _ = prefill(rid, prompt, 2)
            assert live.isdisjoint(pages), (rid, pages)
            live.update(pages)
            peers[rid] = stream, prompt, pages
        assert len(live) == 250 and len(live.intersection(warm[2:])) == 2
        if backfill:
            # Stop will release two pages. The three-page head still cannot fit.
            head = streams.enter_context(http.generate(port, 13, [130] * 48, 1))
        waiter = [900] * 32
        queued = streams.enter_context(http.generate(port, 9, waiter, 1))
        http.wait_metrics(port, active=6, waiting=1 + backfill, inflight=1, pinned=250, committed=PAGES)

        # Only this receipt returns the stopped reader's private page and
        # unused suffix. All five decodes and the waiter now fit exactly.
        late = d.complete(held)
        rows = {row.rid: row for row in d.batch(len(peers))}
        assert rows.keys() == peers.keys()
        for rid, (_, prompt, pages) in peers.items():
            row = rows[rid]
            assert row.pages[:-1] == pages and row.start == len(prompt), row
            assert row.tokens == http.expected_tokens(prompt, 1), row
        granted = p.forward(9, 0, waiter)
        allocated = granted.pages + [page for row in rows.values() for page in row.pages]
        assert len(allocated) == len(set(allocated)) == PAGES
        http.wait_metrics(port, active=6, waiting=int(backfill), inflight=6, pinned=PAGES, committed=PAGES)
        http.reject_receipt(port, d.link, late)
        p.complete(granted)
        pd.complete(pd.transfer(granted))
        http.check_events(queued, 9, http.expected_tokens(waiter, 1))
        if backfill:
            # The credit was consumed on admission, even across the P→D copy.
            # A new one-page arrival must wait despite two free slots.
            small = streams.enter_context(http.generate(port, 14, [140], 1))
            http.wait_metrics(port, active=5, waiting=2, inflight=5, committed=PAGES - 2)
            http.cancel(port, 14, small)
            http.cancel(port, 13, head)

        last = rows.pop(3)
        for rid, row in reversed(rows.items()):
            d.complete(row)
            stream, prompt, _ = peers[rid]
            http.check_events(stream, rid, http.expected_tokens(prompt, 2)[1:])
        http.wait_metrics(port, active=1, inflight=1, pinned=4, committed=4)
        # Four private decode pages are idle. A fifth allocation requires
        # another eviction while the survivor alone protects the old branch.
        _, pressure, _ = prefill(10, [100] * 80, 1)
        assert set(last.pages).isdisjoint(pressure)
        # The checksum worker reads only its immediate predecessor on decode.
        # Inspect every prefix cell on both sides before the final receipt.
        for device in (p, d):
            assert [device.source.kv[page] for page in shared] == initial
        d.complete(last)
        http.check_events(survivor, 3, http.expected_tokens(fork, 2)[1:])
        extra = 2 if backfill else 0
        http.wait_metrics(port, **http.IDLE, terminals=10 + extra, cancelled=1 + extra, stale=1, hits=96)

        # The private decode page is now free and the three oldest edges
        # are finally evictable. Observe physical reuse and a cold fork.
        _, reclaimed, _ = prefill(11, [110] * 64, 1)
        assert set(reclaimed) == set(last.pages), (reclaimed, last)
        prefill(12, prefix + [120], 1)
        http.wait_metrics(port, **http.IDLE, terminals=12 + extra, cancelled=1 + extra, stale=1, hits=96)


def run(binary, *, backfill):
    with ExitStack() as stack:
        sockets = [http.listener(stack) for _ in range(4)]
        ports = [str(sock.getsockname()[1]) for sock in sockets]
        flags = ["--backfill"] if backfill else []
        host = http.start_process(stack, binary, *flags, "--serve-pd-eager", "0", *ports)
        p, d = Mock(PAGES, WIDTH), Mock(PAGES, WIDTH)
        lanes = [
            Lane(stack, sockets[i], MAGIC + i, *stores)
            for i, stores in enumerate(((p,), (d,), (p, d), (d, p)))
        ]
        port = http.listen_port(host.stdout)
        exercise(port, *lanes[:3], backfill=backfill)
        http.request_json(port, "POST", "/drain", status=202)
        assert host.wait(timeout=http.TIMEOUT) == 0
        assert all(lane.reader.read(1) == b"" for lane in lanes)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("survivor checks require Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    binary = parser.parse_args().binary.resolve()
    run(binary, backfill=False)
    run(binary, backfill=True)
    print("Shared prefix survived late cancellation and full-pool eviction pressure")
