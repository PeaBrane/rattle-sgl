"""Exercise the device wire protocol without importing the GPU backend."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
import select
import socket
import struct
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from serving.compute_worker import ProtocolError, serve_connection


CONFIG = struct.pack("<IIII", 0x53474C32, 4, 2, 2)
REPLY = struct.Struct("<QQII")


def _row(rid, ticket, start, pages, tokens):
    header = struct.pack("<QQIII", rid, ticket, start, len(pages), len(tokens))
    words = (*pages, *tokens)
    return header + struct.pack(f"<{len(words)}I", *words)


def _batch(*rows):
    return struct.pack("<I", len(rows)) + b"".join(rows)


def _serve(connection):
    with connection:
        serve_connection(connection, "mock")


@contextmanager
def _worker():
    client, server = socket.socketpair()
    with ThreadPoolExecutor(max_workers=1) as executor, client, server:
        client.settimeout(3)
        done = executor.submit(_serve, server)
        yield client, done


class ComputeWorker(TestCase):
    def test_shared_read_only_prefix_across_batches(self):
        prefix = _row(1, 101, 0, (0, 3), (11, 22))
        first = _row(2**32 + 2, 2**40 + 1, 2, (0, 1), (33,))
        second = _row(2**32 + 3, 2**40 + 2, 2, (0, 2), (44,))
        with _worker() as (client, done), client.makefile("rb") as replies:
            client.sendall(CONFIG + _batch(prefix))
            self.assertEqual(replies.read(4), b"RDY2")
            self.assertEqual(REPLY.unpack(replies.read(REPLY.size)), (1, 101, 118, 0))
            client.sendall(_batch(first, second))
            self.assertEqual(
                list(REPLY.iter_unpack(replies.read(2 * REPLY.size))),
                [(2**32 + 2, 2**40 + 1, 99, 0), (2**32 + 3, 2**40 + 2, 110, 0)],
            )
            client.shutdown(socket.SHUT_WR)
            self.assertEqual(replies.read(1), b"")
            done.result(timeout=3)

    def test_reply_waits_for_quiescence_and_marks_eos(self):
        syncing = Event()
        release = Event()

        def synchronize():
            syncing.set()
            if not release.wait(timeout=3):
                raise TimeoutError("test did not release synchronization")

        request = _batch(_row(1, 101, 0, (0,), (1,)), _row(2, 102, 0, (1,), (2,)))
        adapter = (lambda rows: [151645, 17], synchronize, frozenset({151645}))
        with patch("serving.compute_worker._load_model", return_value=adapter):
            with _worker() as (client, done), client.makefile("rb") as replies:
                client.sendall(CONFIG + request)
                self.assertEqual(replies.read(4), b"RDY2")
                try:
                    self.assertTrue(syncing.wait(timeout=3))
                    self.assertEqual(select.select([client], [], [], 0.05)[0], [])
                finally:
                    release.set()
                self.assertEqual(
                    list(REPLY.iter_unpack(replies.read(2 * REPLY.size))),
                    [(1, 101, 151645, 1), (2, 102, 17, 0)],
                )
                client.shutdown(socket.SHUT_WR)
                done.result(timeout=3)

    def test_failed_synchronization_closes_without_reply(self):
        forward = Mock(return_value=[7])
        synchronize = Mock(side_effect=RuntimeError("device failure"))
        adapter = (forward, synchronize, frozenset())
        with patch("serving.compute_worker._load_model", return_value=adapter), _worker() as (client, done):
            client.sendall(CONFIG + _batch(_row(1, 101, 0, (0,), (1,))))
            with self.assertRaisesRegex(RuntimeError, "device failure"):
                done.result(timeout=3)
            self.assertEqual(client.recv(4), b"RDY2")
            self.assertEqual(client.recv(1), b"")
        forward.assert_called_once()
        synchronize.assert_called_once()

    def test_rejects_whole_batch_before_forward(self):
        first = _row(1, 101, 0, (0,), (1,))
        reads_first = _row(2, 102, 2, (0, 2), (2,))
        for label, data, detail in (
            ("bad magic", b"\0" * 16, "magic"),
            ("oversized config", struct.pack("<IIII", 0x53474C32, 2**30, 2, 2), "dimensions"),
            ("row count", CONFIG + struct.pack("<I", 3), "batch count"),
            ("token count", CONFIG + _batch(struct.pack("<QQIII", 1, 101, 0, 1, 2**32 - 1)), "span"),
            ("page index", CONFIG + _batch(first, _row(2, 102, 0, (4,), (2,))), "page table"),
            ("duplicate page", CONFIG + _batch(_row(1, 101, 0, (0, 0), (1, 2, 3))), "page table"),
            ("duplicate ticket", CONFIG + _batch(first, _row(2, 101, 0, (1,), (2,))), "identity"),
            ("write overlap", CONFIG + _batch(first, _row(2, 102, 0, (0,), (2,))), "write page"),
            ("write then read", CONFIG + _batch(first, reads_first), "write page"),
            ("read then write", CONFIG + _batch(reads_first, first), "write page"),
            ("truncated frame", CONFIG + _batch(first)[:-1], "truncated"),
        ):
            with self.subTest(label=label):
                forward = Mock()
                adapter = (forward, lambda: None, frozenset())
                with (
                    patch("serving.compute_worker._load_model", return_value=adapter),
                    _worker() as (client, done),
                ):
                    client.sendall(data)
                    if label == "truncated frame":
                        client.shutdown(socket.SHUT_WR)
                    with self.assertRaisesRegex(ProtocolError, detail):
                        done.result(timeout=3)
                    with suppress(ConnectionResetError):
                        if data.startswith(CONFIG):
                            self.assertEqual(client.recv(4), b"RDY2")
                        self.assertEqual(client.recv(1), b"")
                forward.assert_not_called()
