"""CPU-only HTTP failure and scheduler boundary checks. No weights or GPU required."""
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

from starlette.requests import ClientDisconnect

from demo.space.chat import Lane, TurnResponse


class Disconnect(IsolatedAsyncioTestCase):
    async def test_failed_write_signals_owner_before_and_during_iteration(self):
        for fail_at in ("http.response.start", "http.response.body"):
            stop = Event()
            entered = []

            async def frames():
                entered.append(True)
                yield "partial"

            async def send(message):
                if message["type"] == fail_at:
                    raise OSError("peer closed")

            response = TurnResponse(frames(), stop)
            with self.assertRaises(ClientDisconnect):
                await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, send)
            self.assertEqual(bool(entered), fail_at == "http.response.body")
            self.assertTrue(stop.is_set())


class SchedulerBoundary(TestCase):
    def test_lost_backing_starts_a_cold_scheduler(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for damaged in (None, b"short"):
                lane = Lane(root / "scheduler", Mock(), str, {0}, 32)
                lane.session, lane.file = "session", root / "cache"
                lane.proc = old = Mock()
                if damaged:
                    lane.file.write_bytes(damaged)
                fresh = Mock(stdin=StringIO(), stdout=StringIO("1\n1\n0 0 0 0 0 80 0\n"))
                stop = Event()
                stop.set()
                with patch("demo.space.chat.subprocess.Popen", return_value=fresh) as spawn:
                    lane.generate("session", [1, 2], 2, stop, lambda event: None)
                old.wait.assert_called_once()
                spawn.assert_called_once()
                lane.worker.assert_not_called()

    def test_queue_abort_acknowledges_only_the_cancelled_ticket(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            stop = Event()
            events = []

            def interrupted(*args):
                stop.set()
                yield fail_if_launched()

            def fail_if_launched():
                raise RuntimeError("Connection closed by visitor while queueing")

            lane = Lane(root / "scheduler", interrupted, str, {0}, 32)
            replies = ("1\n1 1 9 0 1 2 0 12 13\n1 0 1 0 0 79 1\n"
                       "1\n3\n0 0 0 0 0 80 0\n")
            worker = Mock(stdout=StringIO(replies))
            with patch("demo.space.chat.subprocess.Popen", return_value=worker):
                lane.generate("s", [12, 13], 8, stop, events.append)
            commands = [call.args[0].strip() for call in worker.stdin.write.call_args_list]
            self.assertEqual(commands[-3:], ["C 1", "D 1 9 0 1", "M"])
            self.assertEqual([e["type"] for e in events], ["start", "done"])
            self.assertEqual(events[-1]["reason"], "cancelled")
            self.assertEqual(events[-1]["completion_tokens"], 0)
            self.assertIsNone(lane.session)
