"""Local device adapter. The host owns logical pages and completion tickets."""

import argparse
from collections.abc import Callable
from functools import partial
import socket
import struct
import sys
from time import monotonic
from typing import BinaryIO

from .driver import Mock, Row


MAGIC = 0x53474C32
MAX_BATCH = 8
MAX_CACHE_SLOTS = 1 << 18
CONFIG = struct.Struct("<IIII")
COUNT = struct.Struct("<I")
ROW = struct.Struct("<QQIII")
REPLY = struct.Struct("<QQII")


class ProtocolError(ValueError):
    pass


def _read_exact(stream: BinaryIO, length: int) -> bytes:
    data = stream.read(length)
    if len(data) != length:
        raise ProtocolError("truncated device frame")
    return data


def _read_config(stream: BinaryIO) -> tuple[int, int, int]:
    magic, num_pages, page_size, batch_limit = CONFIG.unpack(_read_exact(stream, CONFIG.size))
    if magic != MAGIC:
        raise ProtocolError("invalid device magic")
    if not 0 < num_pages * page_size <= MAX_CACHE_SLOTS:
        raise ProtocolError("invalid device cache dimensions")
    if not 0 < batch_limit <= MAX_BATCH:
        raise ProtocolError("invalid device batch limit")
    return num_pages, page_size, batch_limit


def _read_batch(stream: BinaryIO, count: int, num_pages: int, page_size: int) -> list[Row]:
    rows: list[Row] = []
    requests: set[int] = set()
    tickets: set[int] = set()
    read_pages: set[int] = set()
    write_pages: set[int] = set()
    for _ in range(count):
        rid, ticket, start, page_count, token_count = ROW.unpack(_read_exact(stream, ROW.size))
        if not rid or not ticket or rid in requests or ticket in tickets:
            raise ProtocolError("invalid or duplicate device row identity")
        end = start + token_count
        used_count = (end + page_size - 1) // page_size
        if not token_count or not used_count <= page_count <= num_pages:
            raise ProtocolError("invalid device row span")

        words = page_count + token_count
        entries = struct.unpack(f"<{words}I", _read_exact(stream, words * COUNT.size))
        pages = list(entries[:page_count])
        if len(set(pages)) != page_count or max(pages) >= num_pages:
            raise ProtocolError("invalid device page table")

        # A row can carry reserved suffix pages that this forward does not access.
        accessed = pages[:used_count]
        written = pages[start // page_size:used_count]
        if not write_pages.isdisjoint(accessed) or not read_pages.isdisjoint(written):
            raise ProtocolError("aliased device write page")
        read_pages.update(accessed)
        write_pages.update(written)
        requests.add(rid)
        tickets.add(ticket)
        rows.append(Row(rid, ticket, start, pages, list(entries[page_count:])))
    return rows


def _load_model(
    model: str, num_pages: int, page_size: int,
) -> tuple[Callable[[list[Row]], list[int]], Callable[[], None], frozenset[int]]:
    if model == "mock":
        return Mock(num_pages, page_size).forward, lambda: None, frozenset()

    qwen, sync = load_qwen(model, num_pages, page_size)
    return qwen.forward, sync, frozenset({151643, 151645})


def load_qwen(model: str, num_pages: int, page_size: int):
    import torch

    from .qwen import Qwen

    device = torch.cuda.current_device()
    qwen = Qwen(model, num_pages, page_size)
    # No page is live before readiness. Compile both paths against the new,
    # unreferenced pool. The first user prefill overwrites these slots.
    print("Device weights loaded", flush=True, file=sys.stderr)
    if page_size < 3:
        raise ProtocolError("Qwen warmup requires at least three slots")
    with torch.inference_mode():
        qwen.forward([Row(1, 1, 0, [0], [100, 101])])
        qwen.forward([Row(1, 2, 2, [0], [102])])
        torch.cuda.synchronize(device)
    return qwen, partial(torch.cuda.synchronize, device)


def serve_connection(connection: socket.socket, model: str) -> None:
    with connection.makefile("rb") as stream:
        num_pages, page_size, batch_limit = _read_config(stream)
        start = monotonic()
        forward, synchronize, eos = _load_model(model, num_pages, page_size)
        print(f"Device ready in {monotonic() - start:.2f}s", flush=True, file=sys.stderr)
        connection.sendall(b"RDY2")
        while header := stream.read(COUNT.size):
            if len(header) != COUNT.size:
                raise ProtocolError("truncated device batch count")
            count, = COUNT.unpack(header)
            if not 0 < count <= batch_limit:
                raise ProtocolError("invalid device batch count")
            rows = _read_batch(stream, count, num_pages, page_size)
            try:
                tokens = forward(rows)
            finally:
                # A reply authorizes retirement, so every device user must be quiescent.
                synchronize()
            replies = b"".join(
                REPLY.pack(row.rid, row.ticket, token, int(token in eos))
                for row, token in zip(rows, tokens, strict=True)
            )
            connection.sendall(replies)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--model", required=True, help="mock or a local Qwen3-0.6B model directory")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")
    try:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", args.port))
            listener.listen(1)
            print(f"DEVICE {listener.getsockname()[1]}", flush=True)
            connection, _ = listener.accept()
        with connection:
            serve_connection(connection, args.model)
    except (ProtocolError, OSError) as exc:
        parser.exit(1, f"device worker: {exc}\n")


if __name__ == "__main__":
    main()
