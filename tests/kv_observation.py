"""Deterministic scheduler ownership and reset races without a model or GPU."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event as Gate, get_ident
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, main

from serving.driver import Event
from serving.kv_events import Prefixes, publish
from serving.serialized import Serial


class Owner:
    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.entered = asyncio.Event()
        self.resume = Gate()
        self.thread = None
        self.lookups = []

    def wait(self):
        self.thread = get_ident()
        self.loop.call_soon_threadsafe(self.entered.set)
        if not self.resume.wait(3):
            raise TimeoutError("owner did not receive the test fence")

    def generate(self, rid, tokens, limit, *, emit, stopped):
        self.wait()
        assert stopped()
        emit(Event(rid, None, True, "cancelled"))

    def flush(self):
        self.wait()
        return True

    def lookup(self, tokens):
        self.lookups.append((get_ident(), tokens))
        return len(tokens) - 1

    def stats(self):
        return dict(active=0, waiting=0, pinned=0, committed=0)


class Observation(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.owner = Owner()
        executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(executor.shutdown)
        self.addCleanup(self.owner.resume.set)
        args = SimpleNamespace(model="fixture", served_model_name=None, ignore_eos=False, execution="pd")
        state = (None, 64, self.owner, self.owner, self.owner.stats())
        self.worker = Serial(args, executor, state)
        self.prefixes = Prefixes(2, 8)
        self.worker.observers.append(self.prefixes.observe)

    async def test_logical_cancel_does_not_allow_an_early_probe(self):
        request = self.worker.submit("cancel", [1, 2, 3], 1)
        await asyncio.wait_for(self.owner.entered.wait(), 2)
        self.assertTrue(self.worker.cancel(request))
        self.assertFalse(self.worker.active)
        self.assertIsNone(await self.worker.inspect_cache(self.prefixes.probe()))
        self.assertIsNone(self.worker.submit("next", [4, 5], 1))
        self.owner.resume.set()
        await self.worker.current
        self.assertFalse(self.worker.failed)
        frozen = self.prefixes.probe()
        self.prefixes.observe([7, 8])
        view = await self.worker.inspect_cache(frozen)
        self.assertEqual(list(view.values()), [(None, (1, 2))])
        self.assertNotEqual(get_ident(), self.owner.thread)
        self.assertEqual(self.owner.lookups, [(self.owner.thread, [1, 2, 0])])

    async def test_disconnected_flush_still_resets_the_feed(self):
        self.prefixes.observe([1, 2])
        client = asyncio.create_task(self.worker.flush())
        await asyncio.wait_for(self.owner.entered.wait(), 2)
        client.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await client
        self.assertTrue(self.worker.forward_in_progress)
        self.assertEqual(self.prefixes.resets, 0)
        self.owner.resume.set()
        self.assertTrue(await self.worker.current)
        self.assertEqual(self.prefixes.resets, 1)
        self.assertEqual(await self.worker.inspect_cache(self.prefixes.probe()), {})

    async def test_invalidation_discards_an_already_sampled_store(self):
        self.prefixes.observe([1, 2])
        sent = asyncio.Queue()
        original = self.worker.inspect_cache

        async def race(probe):
            view = await original(probe)
            if view:
                self.prefixes.observe(None)
            return view

        self.worker.inspect_cache = race
        subscription = iter([True])
        task = asyncio.create_task(publish(
            self.worker, self.prefixes, lambda: next(subscription, None),
            lambda seq, events: sent.put_nowait((seq, events)),
        ))
        try:
            result = await asyncio.wait_for(sent.get(), 2)
            self.assertEqual(result, (0, [{"type": "AllBlocksCleared"}]))
            self.assertEqual(len(self.owner.lookups), 1)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task


if __name__ == "__main__":
    main()
