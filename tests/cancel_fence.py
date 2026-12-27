"""Exercise the last stop poll and a blocked consumer without loading a model."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event as Barrier
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase

from serving.driver import Event
from serving.serialized import Serial


class PausedWorker:
    def __init__(self):
        self.ready = Barrier()
        self.finish = Barrier()
        self.settled = False

    def stats(self):
        return dict(active=0, waiting=0, pinned=0, committed=0)

    def generate(self, rid, tokens, limit, *, emit, stopped):
        emit(Event(rid, 17, False, ""))
        emit(Event(rid, 18, False, ""))
        if stopped():
            raise AssertionError("test cancelled before final poll")
        self.ready.set()
        if not self.finish.wait(5):
            raise TimeoutError("test settlement blocked")
        self.settled = True
        emit(Event(rid, 19, True, "length"))


class Cancellation(IsolatedAsyncioTestCase):
    async def test_cancel_discards_backlog_but_waits_for_issued_settlement(self):
        args = SimpleNamespace(model="mock", execution="spec", served_model_name="", ignore_eos=True)
        worker = PausedWorker()
        with ThreadPoolExecutor(max_workers=1) as executor:
            server = Serial(args, executor, (None, 128, worker, worker, worker.stats()))
            stream = server.submit("id", [10], 3)
            try:
                self.assertTrue(await asyncio.to_thread(worker.ready.wait, 3))
                self.assertEqual((await stream.events.get()).token, 17)
                self.assertEqual(stream.events.qsize(), 1)
                cancel = asyncio.create_task(server.confirm_cancel(stream))
                await asyncio.sleep(0)
                terminal = await asyncio.wait_for(stream.events.get(), 1)
                self.assertEqual(terminal, Event(stream.rid, None, True, "cancelled"))
                self.assertFalse(cancel.done())
                self.assertFalse(worker.settled)
                self.assertIsNone(server.submit("id", [10], 3))
            finally:
                worker.finish.set()
            self.assertTrue(await asyncio.wait_for(cancel, 2))
            self.assertTrue(worker.settled)
            self.assertFalse(server.forward_in_progress)
            self.assertTrue(stream.events.empty())
            self.assertFalse(await server.confirm_cancel(stream))
            self.assertEqual((server.cancelled_requests, server.finished_requests), (1, 0))
