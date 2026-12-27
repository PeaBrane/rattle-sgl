"""Packed speculative execution for the native --serve-spec reactor."""

import argparse
from dataclasses import dataclass, replace
import socket
import struct
from typing import BinaryIO

from .compute_worker import CONFIG, COUNT, ProtocolError, _read_batch, _read_exact, load_qwen
from .driver import Mock, Row

MAGIC = 0x53504331
WIDTH = 4
GRANT = struct.Struct("<QQQII")
REPLY = struct.Struct("<QQQ6I")


def _predict(model, rows: list[Row], widths: tuple[int, ...]) -> list[int]:
    if not any(widths):
        return model.forward(rows)
    if isinstance(model, Mock):
        result = []
        for row, n in zip(rows, widths, strict=True):
            pending = len(row.tokens) - n
            result.extend(model.forward([replace(row, tokens=row.tokens[:pending])]))
            for i in range(pending, len(row.tokens)):
                step = replace(row, start=row.start + i, tokens=[row.tokens[i]])
                result.extend(model.forward([step]))
        return result

    import torch

    inputs, plan = model._pack(rows)
    ends = plan[0][1:].tolist()
    positions = [
        pos for end, n in zip(ends, widths, strict=True)
        for pos in range(end - n - 1, end)
    ]
    with torch.inference_mode(), torch.cuda.stream(model.stream):
        model.prefill.plan(
            *plan, 16, 8, 128, model.page_size,
            causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
        )
        tails = torch.tensor(positions, dtype=torch.long, device="cuda")
        logits = model._run(model.prefill, inputs.cuda(non_blocking=True), tails)
        return logits.argmax(dim=-1).tolist()


def _scrub(model, row: Row, start: int, end: int) -> None:
    if isinstance(model, Mock):
        for pos in range(start, end):
            page, slot = divmod(pos, model.width)
            model.kv[row.pages[page]][slot] = 0
        return

    import torch

    with torch.inference_mode(), torch.cuda.stream(model.stream):
        while start < end:
            page, offset = divmod(start, model.page_size)
            n = min(model.page_size - offset, end - start)
            for layer in model.layers:
                for cache in layer.cache:
                    cache[row.pages[page], offset:offset + n].zero_()
            start += n


@dataclass
class Pending:
    row: Row
    width: int
    cleared: int | None = None


class Worker:
    """One batch owns its descriptors through the last possible enlarged scrub."""

    def __init__(self, model, synchronize):
        self.model = model
        self.synchronize = synchronize
        self.staged: dict[tuple[int, int], Pending] = {}
        self.serial = 0

    def forward(self, rows: list[Row], widths: tuple[int, ...]) -> bytes:
        if any(item.cleared is None for item in self.staged.values()):
            raise ProtocolError("missing speculative cleanup")
        self.staged.clear()
        for row, width in zip(rows, widths, strict=True):
            if not 0 <= width <= WIDTH or not 1 <= len(row.tokens) - width <= 128:
                raise ProtocolError("invalid speculative extent")
            if row.ticket <= self.serial:
                raise ProtocolError("stale speculative launch")
            self.serial = row.ticket
            if width:
                self.staged[row.rid, row.ticket] = Pending(row, width)
        try:
            predictions = _predict(self.model, rows, widths)
        finally:
            self.synchronize()
        if len(predictions) != len(rows) + sum(widths):
            raise ProtocolError("wrong speculative prediction count")
        replies = bytearray()
        offset = 0
        for row, width in zip(rows, widths, strict=True):
            count = width + 1
            tokens = predictions[offset:offset + count]
            offset += count
            replies.extend(REPLY.pack(row.rid, row.ticket, 0, count, *tokens, *([0] * (WIDTH - width))))
        return bytes(replies)

    def grant(self, rid: int, launch: int, grant: int, clear: int, end: int) -> bytes:
        item = self.staged.get((rid, launch))
        if item is None or grant <= self.serial:
            raise ProtocolError("stale speculative grant")
        row = item.row
        if end != row.start + len(row.tokens) or not (clear == row.start or end - item.width <= clear <= end):
            raise ProtocolError("invalid speculative cleanup")
        if item.cleared is not None and (clear != row.start or item.cleared == row.start):
            raise ProtocolError("invalid speculative rollback")
        self.serial = grant
        try:
            _scrub(self.model, row, clear, end)
        finally:
            self.synchronize()
        item.cleared = clear
        return REPLY.pack(rid, launch, grant, 1, clear, end, 0, 0, 0)


def serve(stream: BinaryIO, link: socket.socket, model_path: str) -> None:
    config = CONFIG.unpack(_read_exact(stream, CONFIG.size))
    if config != (MAGIC, 256, 16, 8):
        raise ProtocolError("unsupported speculative layout")
    _, pages, size, limit = config
    if model_path == "mock":
        worker = Worker(Mock(pages, size), lambda: None)
    else:
        worker = Worker(*load_qwen(model_path, pages, size))
        # Compile multi-position logits before starting the host batch clock.
        _predict(worker.model, [Row(1, 1, 0, [0], [100, 101, 102])], (2,))
        worker.synchronize()
    link.sendall(b"SPC1")
    while header := stream.read(COUNT.size):
        if len(header) != COUNT.size:
            raise ProtocolError("truncated speculative header")
        count, = COUNT.unpack(header)
        if not count:
            link.sendall(worker.grant(*GRANT.unpack(_read_exact(stream, GRANT.size))))
            continue
        if count > limit:
            raise ProtocolError("oversized speculative batch")
        widths = struct.unpack(f"<{count}I", _read_exact(stream, count * COUNT.size))
        rows = _read_batch(stream, count, pages, size)
        link.sendall(worker.forward(rows, widths))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--model", required=True, help="mock or a local Qwen3-0.6B directory")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", args.port))
        listener.listen(1)
        print(f"DEVICE {listener.getsockname()[1]}", flush=True)
        link, _ = listener.accept()
    with link, link.makefile("rb") as stream:
        link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        serve(stream, link, args.model)


if __name__ == "__main__":
    main()
