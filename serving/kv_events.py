"""Bounded scheduler observations and an opt-in Dynamo ZMQ event source."""

import asyncio
from collections import OrderedDict
from contextlib import suppress
import logging
import re
import time

from protocols.route.index import MAX_PAGES, page_keys

from .http_server import SERVICE


LOG = logging.getLogger(__name__)
POLL_SECONDS = 0.1
SNAPSHOT_SECONDS = 5.0


class Prefixes:
    """Track candidates separately from what the scheduler has acknowledged."""

    def __init__(self, page_size: int, num_pages: int):
        self.width = page_size
        self.limit = min(num_pages, MAX_PAGES)
        self.probes = OrderedDict()
        self.pages = 0
        self.resets = 0

    def observe(self, tokens: list[int] | None) -> None:
        if tokens is None:
            self.probes.clear()
            self.pages = 0
            self.resets += 1
            return
        count = min(len(tokens) // self.width, self.limit)
        if not count:
            return
        prefix = tuple(tokens[:count * self.width])
        if prefix in self.probes:
            self.probes.move_to_end(prefix)
            return
        self.probes[prefix] = page_keys(prefix, self.width)
        self.pages += count
        while self.pages > self.limit or len(self.probes) > 64:
            self.pages -= len(self.probes.popitem(last=False)[1])

    def probe(self):
        # Another request can change the candidate set while a model thread
        # probes the scheduler. Each prefix and its keys are immutable here.
        candidates = tuple(self.probes.items())
        return lambda driver: self._resident(driver, candidates)

    def _resident(self, driver, candidates) -> dict[int, tuple[int | None, tuple[int, ...]]]:
        # The trailing token keeps the last page eligible.
        result = {}
        for prefix, keys in candidates:
            hit = driver.lookup([*prefix, 0])
            parent = None
            for i, key in enumerate(keys[:hit // self.width]):
                edge = (parent, prefix[i * self.width:(i + 1) * self.width])
                if result.setdefault(key, edge) != edge:
                    break  # Never attach a suffix to a conflicting fingerprint.
                parent = key
        return result


def changes(previous, current, full):
    events = []
    if full:
        events.append({"type": "AllBlocksCleared"})
        previous = {}
    removed = [key for key in reversed(previous) if previous[key] != current.get(key)]
    if removed:
        events.append({"type": "BlockRemoved", "block_hashes": removed, "medium": "GPU"})
    chain = None
    for key, edge in current.items():
        if previous.get(key) == edge:
            continue
        parent, tokens = edge
        if chain is None or parent != chain["block_hashes"][-1]:
            chain = {
                "type": "BlockStored", "block_hashes": [], "parent_block_hash": parent,
                "token_ids": [], "block_size": len(tokens), "medium": "GPU",
            }
            events.append(chain)
        chain["block_hashes"].append(key)
        chain["token_ids"].extend(tokens)
    return events


async def publish(service, prefixes, subscription, send):
    previous = {}
    sequence = 0
    resets = 0
    subscribed = False
    snapshot_at = 0.0
    failed = False
    last_sample = None
    while True:
        await asyncio.sleep(POLL_SECONDS)
        try:
            change = subscription()
            if change is not None:
                subscribed = change
                snapshot_at = 0.0
            if not subscribed:
                continue
            now = time.monotonic()
            generation = prefixes.resets
            full = now >= snapshot_at or resets != generation
            sample = service.submitted_requests, service.forward_batches, service.failed
            if not full and sample == last_sample and not service.active:
                continue
            current = {} if service.failed else await service.inspect_cache(prefixes.probe())
            if current is None or generation != prefixes.resets:
                continue
            last_sample = sample
            events = changes(previous, current, full)
            if not events:
                continue
            send(sequence, events)
            sequence += 1
            previous = current
            resets = generation
            if full:
                snapshot_at = now + SNAPSHOT_SECONDS
            failed = False
        except Exception:
            # A lost or partially prepared batch invalidates the delta baseline.
            if not failed:
                LOG.exception("KV publication failed, retrying with a full snapshot")
            failed = True
            snapshot_at = 0.0


def install(app, endpoint: str, page_size: int, num_pages: int) -> None:
    match = re.fullmatch(r"tcp://127\.0\.0\.1:([1-9][0-9]{0,4})", endpoint)
    if not match or int(match[1]) > 65535:
        raise ValueError("KV endpoint must be tcp://127.0.0.1:<port> with port 1..65535")

    async def runtime(app):
        import msgpack
        import zmq

        service = app[SERVICE]
        prefixes = Prefixes(page_size, num_pages)
        with zmq.Context() as context, context.socket(zmq.XPUB) as socket:
            socket.linger = 0
            socket.sndhwm = 8
            socket.rcvhwm = 32
            socket.xpub_verbose = 1
            socket.bind(endpoint)

            def subscription():
                # XPUB_VERBOSE reports every subscribe and only the last unsubscribe.
                with suppress(zmq.Again):
                    message = socket.recv(flags=zmq.DONTWAIT)
                    if message in (b"\x01", b"\x00"):
                        return message == b"\x01"
                return None

            def send(sequence, events):
                payload = msgpack.packb([time.time(), events, 0], use_bin_type=True)
                socket.send_multipart([b"", sequence.to_bytes(8, "big"), payload], flags=zmq.DONTWAIT)

            service.observers.append(prefixes.observe)
            task = asyncio.create_task(publish(service, prefixes, subscription, send))
            try:
                yield
            finally:
                if prefixes.observe in service.observers:
                    service.observers.remove(prefixes.observe)
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    app.cleanup_ctx.append(runtime)
