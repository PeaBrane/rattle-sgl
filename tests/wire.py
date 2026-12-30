"""Shared device frame codecs for loopback assertions and fault injection."""

from collections.abc import Iterator
import struct
from typing import BinaryIO

from tests.fixtures.driver import Row


MAGIC = 0x53474C32
MAX_BATCH = 8
MAX_CACHE_SLOTS = 1 << 18
EOS = frozenset({151643, 151645})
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


def _read_batches(
    stream: BinaryIO, num_pages: int, page_size: int, batch_limit: int,
) -> Iterator[list[Row]]:
    while header := stream.read(COUNT.size):
        if len(header) != COUNT.size:
            raise ProtocolError("truncated device batch count")
        count, = COUNT.unpack(header)
        if not 0 < count <= batch_limit:
            raise ProtocolError("invalid device batch count")
        yield _read_batch(stream, count, num_pages, page_size)


def _pack_replies(rows: list[Row], tokens: list[int], eos: frozenset[int]) -> bytes:
    return b"".join(
        REPLY.pack(row.rid, row.ticket, token, int(token in eos))
        for row, token in zip(rows, tokens, strict=True)
    )


def _row(rid, ticket, start, pages, tokens):
    header = ROW.pack(rid, ticket, start, len(pages), len(tokens))
    words = (*pages, *tokens)
    return header + struct.pack(f"<{len(words)}I", *words)


def _batch(*rows):
    return COUNT.pack(len(rows)) + b"".join(rows)
