"""Exercise the Rust compute worker's loopback protocol with the CPU mock."""

from contextlib import ExitStack, contextmanager, suppress
import select
import socket
import struct
from unittest import TestCase

from tests import reactor
from tests.executor import executor_command
from tests.wire import EOS, REPLY, Row, _batch, _pack_replies, _row


CONFIG = struct.pack("<IIII", 0x53474C32, 4, 2, 2)


@contextmanager
def _worker():
    with ExitStack() as stack:
        process = reactor.start_process(stack, *executor_command("mock"), capture_stderr=True)
        port = reactor.listen_port(process.stdout, b"DEVICE")
        with socket.create_connection((reactor.HOST, port), timeout=3) as client:
            yield client, process


class ComputeWorker(TestCase):
    def test_shared_read_only_prefix_across_batches(self):
        prefix = _row(1, 101, 0, (0, 3), (11, 22))
        first = _row(2**32 + 2, 2**40 + 1, 2, (0, 1), (33,))
        second = _row(2**32 + 3, 2**40 + 2, 2, (0, 2), (44,))
        with _worker() as (client, process), client.makefile("rb") as replies:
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
            self.assertEqual(process.wait(timeout=3), 0)

    def test_no_early_receipt_for_a_fragmented_batch(self):
        request = _batch(_row(1, 101, 0, (0,), (1,)), _row(2, 102, 0, (1,), (2,)))
        with _worker() as (client, process), client.makefile("rb") as replies:
            client.sendall(CONFIG)
            self.assertEqual(replies.read(4), b"RDY2")
            client.sendall(request[:-1])
            self.assertEqual(select.select([client], [], [], 0.05)[0], [])
            client.sendall(request[-1:])
            client.shutdown(socket.SHUT_WR)
            self.assertEqual(
                list(REPLY.iter_unpack(replies.read())),
                [(1, 101, reactor.expected_tokens([1], 1)[0], 0),
                 (2, 102, reactor.expected_tokens([2], 1)[0], 0)],
            )
            self.assertEqual(process.wait(timeout=3), 0)

    def test_fault_codec_marks_only_stop_tokens(self):
        # The checksum worker never emits EOS. Fault tests inject these replies.
        rows = [Row(i, 100 + i, 0, [i], [1]) for i in range(1, 4)]
        packed = _pack_replies(rows, [151645, 17, 151643], EOS)
        self.assertEqual(list(struct.iter_unpack("<QQII", packed)), [
            (1, 101, 151645, 1), (2, 102, 17, 0), (3, 103, 151643, 1),
        ])
        with self.assertRaises(ValueError):
            _pack_replies(rows, [17], EOS)

    def test_rejects_whole_batch_without_any_receipt(self):
        first = _row(1, 101, 0, (0,), (1,))
        reads_first = _row(2, 102, 2, (0, 2), (2,))
        for label, data, detail in (
            ("bad magic", b"\0" * 16, "magic"),
            ("oversized config", struct.pack("<IIII", 0x53474C32, 2**30, 2, 2), "layout"),
            ("row count", CONFIG + struct.pack("<I", 3), "batch count"),
            ("token count", CONFIG + _batch(struct.pack("<QQIII", 1, 101, 0, 1, 2**32 - 1)), "span"),
            ("page index", CONFIG + _batch(first, _row(2, 102, 0, (4,), (2,))), "page table"),
            ("duplicate page", CONFIG + _batch(_row(1, 101, 0, (0, 0), (1, 2, 3))), "duplicate page"),
            ("duplicate ticket", CONFIG + _batch(first, _row(2, 101, 0, (1,), (2,))), "identity"),
            ("write overlap", CONFIG + _batch(first, _row(2, 102, 0, (0,), (2,))), "write page"),
            ("write then read", CONFIG + _batch(first, reads_first), "write page"),
            ("read then write", CONFIG + _batch(reads_first, first), "write page"),
            ("invalid token", CONFIG + _batch(first, _row(2, 102, 0, (1,), (151936,))), "vocabulary"),
            ("truncated frame", CONFIG + _batch(first)[:-1], "truncated"),
        ):
            with self.subTest(label=label), _worker() as (client, process), client.makefile("rb") as replies:
                client.sendall(data[:len(CONFIG)])
                if data.startswith(CONFIG):
                    self.assertEqual(replies.read(4), b"RDY2")
                    client.sendall(data[len(CONFIG):])
                if label == "truncated frame":
                    client.shutdown(socket.SHUT_WR)
                with suppress(ConnectionResetError):
                    self.assertEqual(replies.read(1), b"")
                self.assertEqual(process.wait(timeout=3), 1)
                self.assertIn(detail, process.stderr.read().decode())
