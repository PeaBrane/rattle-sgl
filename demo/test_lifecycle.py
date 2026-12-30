"""CPU-only HTTP failure and scheduler boundary checks. No weights or GPU required."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shlex import quote
from subprocess import Popen
from tempfile import TemporaryDirectory
from threading import Event
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

from starlette.requests import ClientDisconnect

from demo.space.hosting import TurnResponse
from runtime.chat import Lane, MAX_PROMPT, StopSignal


RELEASED = "0 0 0 1 0 79 0"


def scheduler(*exchanges):
    script = ["set -eu"]
    for command, response in exchanges:
        script.extend(("IFS= read -r line", f'[ "$line" = {quote(command)} ]'))
        if response is not None:
            script.append(f"printf '%s\\n' {quote(response)}")
    script.append("while IFS= read -r line; do :; done")

    def spawn(_args, **kwargs):
        return Popen(["/bin/sh", "-c", "\n".join(script)], **kwargs)

    return spawn


class Disconnect(IsolatedAsyncioTestCase):
    async def test_failed_write_signals_owner_before_and_during_iteration(self):
        for fail_at in ("http.response.start", "http.response.body"):
            stop = StopSignal()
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
                fresh = scheduler(("80 16 1 128", None), ("S 1 2 1 2", "1"), ("C 1", "1"),
                                  ("M", RELEASED))
                stop = StopSignal()
                stop.set()
                with patch("runtime.chat.subprocess.Popen", side_effect=fresh) as spawn:
                    lane.generate("session", [1, 2], 2, stop, lambda event: None)
                old.wait.assert_called_once()
                spawn.assert_called_once()
                lane.worker.assert_not_called()

    def test_queue_abort_acknowledges_only_the_cancelled_ticket(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            stop = StopSignal()
            events = []

            def interrupted(*args):
                stop.set()
                yield fail_if_launched()

            def fail_if_launched():
                raise RuntimeError("Connection closed by visitor while queueing")

            lane = Lane(root / "scheduler", interrupted, str, {0}, 32)
            child = scheduler(("80 16 1 128", None), ("S 1 8 12 13", "1"),
                              ("P", "1 1 9 0 1 2 0 12 13"), ("M", "1 0 1 0 0 79 1"),
                              ("C 1", "1"), ("D 1 9 0 1", "3"), ("M", RELEASED))
            with patch("runtime.chat.subprocess.Popen", side_effect=child):
                lane.generate("s", [12, 13], 8, stop, events.append)
            self.assertEqual([e["type"] for e in events], ["start", "done"])
            self.assertEqual(events[-1]["reason"], "cancelled")
            self.assertEqual(events[-1]["completion_tokens"], 0)
            self.assertIsNone(lane.session)

    def test_silent_child_is_retired_and_next_turn_recovers(self):
        with TemporaryDirectory() as directory:
            lane = Lane(Path(directory) / "scheduler", Mock(), str, {0}, 32)
            silent = scheduler(("80 16 1 128", None), ("S 1 2 1 2", None))
            child = None

            def spawn(*args, **kwargs):
                nonlocal child
                child = silent(*args, **kwargs)
                return child

            stop = StopSignal()
            with (patch("runtime.chat.subprocess.Popen", side_effect=spawn),
                  patch("runtime.chat.PIPE_TIMEOUT", 0.2)):
                with self.assertRaisesRegex(TimeoutError, "Scheduler pipe timed out"):
                    lane.generate("s", [1, 2], 2, stop, lambda event: None)
            self.assertIsNotNone(child.poll())
            self.assertIsNone(lane.proc)
            self.assertIsNone(lane.session)
            self.assertFalse(stop.set())

            fresh = scheduler(("80 16 1 128", None), ("S 2 2 1 2", "1"), ("C 2", "1"),
                              ("M", RELEASED))
            stop = StopSignal()
            stop.set()
            events = []
            with patch("runtime.chat.subprocess.Popen", side_effect=fresh):
                lane.generate("s", [1, 2], 2, stop, events.append)
            self.assertEqual(events[-1]["reason"], "cancelled")


class Finalization(TestCase):
    def test_stop_wins_at_terminal_reply_final_stats_or_export(self):
        for boundary in ("acknowledgement", "stats", "export"):
            with self.subTest(boundary=boundary), TemporaryDirectory() as directory:
                root = Path(directory)
                stop, entered, resume = StopSignal(), Event(), Event()
                events = []

                def pause():
                    entered.set()
                    if not resume.wait(3):
                        raise RuntimeError("Test did not resume finalization")

                def worker(filename, row):
                    Path(filename).write_bytes(bytes(32))
                    self.assertIsNone((yield 4))
                    self.assertEqual(boundary, "export")
                    pause()
                    raise RuntimeError("Connection closed by visitor during export")

                lane = Lane(root / "scheduler", worker, str, {0}, 32)
                child = scheduler(("80 16 1 128", None), ("S 1 1 1 2", "1"),
                                  ("P", "1 1 9 0 1 2 0 1 2"), ("M", "1 0 1 0 0 79 1"),
                                  ("D 1 9 4 0", "2"), ("M", RELEASED))
                rpc = lane.rpc
                terminal = False

                def observe(command):
                    nonlocal terminal
                    reply = rpc(command)
                    if command.startswith("D "):
                        terminal = True
                        if boundary == "acknowledgement":
                            pause()
                    if terminal and command == "M" and boundary == "stats":
                        pause()
                    return reply

                with (patch("runtime.chat.subprocess.Popen", side_effect=child),
                      patch.object(lane, "rpc", side_effect=observe), ThreadPoolExecutor() as pool):
                    turn = pool.submit(lane.generate, "s", [1, 2], 1, stop, events.append)
                    try:
                        self.assertTrue(entered.wait(3))
                        self.assertTrue(stop.set())
                    finally:
                        resume.set()
                    turn.result(timeout=3)
                self.assertEqual([event["type"] for event in events], ["start", "done"])
                self.assertEqual(events[-1]["reason"], "cancelled")
                self.assertEqual(events[-1]["completion_tokens"], 0)
                self.assertFalse(stop.set())
                self.assertIsNone(lane.session)
                self.assertIsNone(lane.proc)
                self.assertFalse((root / "kv-1").exists())

    def test_stop_after_commit_is_rejected_and_cache_survives(self):
        with TemporaryDirectory() as directory:
            stop = StopSignal()
            events = []

            def worker(filename, row):
                self.assertIsNone((yield 4))
                Path(filename).write_bytes(bytes(32))

            def emit(event):
                if event["type"] == "update":
                    self.assertFalse(stop.set())
                events.append(event)

            child = scheduler(("80 16 1 128", None), ("S 1 1 1 2", "1"),
                              ("P", "1 1 9 0 1 2 0 1 2"), ("M", "1 0 1 0 0 79 1"),
                              ("D 1 9 4 0", "2"), ("M", RELEASED))
            lane = Lane(Path(directory) / "scheduler", worker, str, {0}, 32)
            self.addCleanup(lane.reset)
            with patch("runtime.chat.subprocess.Popen", side_effect=child):
                lane.generate("s", [1, 2], 1, stop, emit)
            self.assertEqual(events[-1]["reason"], "length")
            self.assertEqual(events[-1]["completion_tokens"], 1)
            self.assertFalse(stop.is_set())
            self.assertEqual(lane.session, "s")
            self.assertEqual(lane.file.stat().st_size, 32)


class ColdLane(TestCase):
    def test_full_prefill_and_single_token_decode_retire_without_cache_reporting(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            prompt = [121314] * MAX_PROMPT
            prompt_ids = " ".join(map(str, prompt))
            pages = " ".join(map(str, range(MAX_PROMPT // 16)))

            def worker(filename, row):
                self.assertIsNone(filename)
                self.assertEqual(row, (0, list(range(64)), prompt))
                self.assertEqual((yield 4), (MAX_PROMPT, list(range(65)), [4]))
                self.assertIsNone((yield 5))

            lane = Lane(root / "scheduler", worker, lambda ids: "".join(map(str, ids)), {0}, None)
            for rid in (1, 2):
                child = scheduler(("80 16 1 1024", None), (f"S {rid} 2 {prompt_ids}", "1"),
                                  ("P", f"1 {rid} 1 0 64 1024 {pages} {prompt_ids}"),
                                  ("M", "1 0 64 0 0 16 65"), (f"D {rid} 1 4 0", "1"),
                                  ("M", "1 0 64 64 0 16 65"),
                                  ("P", f"1 {rid} 2 1024 65 1 {pages} 64 4"),
                                  (f"D {rid} 2 5 0", "2"), ("M", RELEASED))
                events = []
                with patch("runtime.chat.subprocess.Popen", side_effect=child):
                    lane.generate("same-session", prompt, 2, StopSignal(), events.append)
                self.assertEqual([e["type"] for e in events], ["start", "update", "update", "done"])
                self.assertEqual([e["text"] for e in events[1:]], ["4", "45", "45"])
                for event in events[:-1]:
                    self.assertEqual(set(event["stats"]), {"active", "waiting"})
                self.assertEqual(events[0]["cached_tokens"], 0)
                self.assertEqual(events[-1]["cached_tokens"], 0)
                self.assertEqual(events[-1]["stats"], dict(active=0, waiting=0, pinned=0, committed=0))
                self.assertIsNone(lane.proc)
                self.assertIsNone(lane.file)
                self.assertEqual(list(root.iterdir()), [])

    def test_rejects_partial_or_warm_prefill_and_invalid_decode_geometry(self):
        for invalid in ("1 1 1 0 1 1 0 1", "1 1 1 1 1 2 0 1 2",
                        "1 1 2 2 1 2 0 4 5", "1 1 2 1 1 1 0 4"):
            with self.subTest(plan=invalid), TemporaryDirectory() as directory:
                work = []

                def worker(filename, row):
                    work.append(row)
                    work.append((yield 4))

                admission = [("80 16 1 1024", None), ("S 1 2 1 2", "1")]
                decoding = invalid.split()[2] == "2"
                if decoding:
                    admission.extend((("P", "1 1 1 0 1 2 0 1 2"), ("M", "1 0 1 0 0 79 1"),
                                      ("D 1 1 4 0", "1"), ("M", "1 0 1 0 0 79 1")))
                child = scheduler(*admission, ("P", invalid))
                lane = Lane(Path(directory) / "scheduler", worker, str, {0}, None)
                with patch("runtime.chat.subprocess.Popen", side_effect=child):
                    with self.assertRaisesRegex(RuntimeError, "Invalid cold scheduler plan"):
                        lane.generate("s", [1, 2], 2, StopSignal(), lambda event: None)
                self.assertEqual(len(work), int(decoding))
                self.assertIsNone(lane.proc)
