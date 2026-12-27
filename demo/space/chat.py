"""One serialized chat lane. The model can only advance a ticket issued by Rattle."""
import base64
import hashlib
import lzma
import os
from pathlib import Path
import re
import subprocess
from time import monotonic

from starlette.responses import StreamingResponse

PAGES, WIDTH, CHUNK = 80, 16, 128
MAX_PROMPT, MAX_OUTPUT = 1024, 128
KEY = re.compile(r"[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}")
FIELDS = ("active", "waiting", "pinned", "cached", "hits", "free", "committed")
DIGEST = "89d679250cc4eae063fabb47091fe96ab45e2d1eca2e11215c1d2f266e9490b9"


class TurnResponse(StreamingResponse):
    def __init__(self, content, stop):
        super().__init__(content, media_type="application/x-ndjson",
                         headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        self.stop = stop

    async def __call__(self, scope, receive, send):
        # A broken connection can fail the header write before the iterator starts.
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.stop.set()


def install(directory):
    encoded = "".join(os.environ.pop(f"SCHEDULER_{i}") for i in range(5))
    release = lzma.decompress(base64.b64decode(encoded, validate=True))
    if hashlib.sha256(release).hexdigest() != DIGEST:
        raise RuntimeError("Unrecognized scheduler release")
    binary = Path(directory) / "scheduler"
    binary.write_bytes(release)
    binary.chmod(0o700)
    return binary


def validate(body):
    if not isinstance(body, dict) or set(body) != {"id", "session", "messages", "max_tokens"}:
        raise ValueError("Invalid chat request.")
    for key in ("id", "session"):
        if not isinstance(body[key], str) or not KEY.fullmatch(body[key]):
            raise ValueError("Invalid chat identifier.")
    limit = body["max_tokens"]
    if type(limit) is not int or not 1 <= limit <= MAX_OUTPUT:
        raise ValueError("Choose between 1 and 128 output tokens.")
    messages = body["messages"]
    if not isinstance(messages, list) or not 1 <= len(messages) <= 12 or len(messages) % 2 == 0:
        raise ValueError("Please start a new chat after six turns.")
    total = 0
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict) or set(msg) != {"role", "content"}:
            raise ValueError("Invalid chat message.")
        if msg["role"] != ("user" if i % 2 == 0 else "assistant"):
            raise ValueError("Messages must alternate, ending with your question.")
        content = msg["content"]
        if not isinstance(content, str) or not content.strip() or "<|" in content:
            raise ValueError("Enter a message without reserved control tokens.")
        content.encode("utf-8")
        total += len(content)
    if total > 4096:
        raise ValueError("This conversation is too long. Try a shorter message or a new chat.")


class Lane:
    def __init__(self, binary, worker, decode, eos, kv_bytes):
        self.binary = binary
        self.worker = worker
        self.decode = decode
        self.eos = eos
        self.kv_bytes = kv_bytes
        self.proc = self.session = self.file = None
        self.serial = 0

    def reset(self):
        self.session = None
        if self.file is not None:
            self.file.unlink(missing_ok=True)
            self.file = None
        if self.proc is not None:
            proc, self.proc = self.proc, None
            try:
                proc.stdin.close()
                proc.wait(timeout=2)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait()
            finally:
                proc.stdout.close()

    def rpc(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        answer = self.proc.stdout.readline()
        if not answer:
            raise RuntimeError("Scheduler offline")
        return list(map(int, answer.split()))

    def stats(self):
        return dict(zip(FIELDS, self.rpc("M"), strict=True))

    def plan(self):
        batch, rid, ticket, start, n, count, *data = self.rpc("P")
        pages = data[:n]
        if (batch != 1 or rid != self.serial or count + n != len(data)
                or not 1 <= count <= CHUNK or not 0 <= start < start + count <= PAGES * WIDTH
                or n != (start + count + WIDTH - 1) // WIDTH or len(set(pages)) != n
                or any(p < 0 or p >= PAGES for p in pages)):
            raise RuntimeError("Invalid scheduler plan")
        return ticket, (start, pages, data[n:])

    def generate(self, session, prompt, limit, stop, emit):
        self.serial += 1
        rid = self.serial
        if (session != self.session or self.file is None or not self.file.is_file()
                or self.file.stat().st_size != self.kv_bytes):
            self.reset()
            self.proc = subprocess.Popen([self.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         text=True, encoding="ascii", env={})
            self.proc.stdin.write(f"{PAGES} {WIDTH} 1 {CHUNK}\n")
            self.file = self.binary.parent / f"kv-{rid}"
            self.session = session
        if self.rpc(f"S {rid} {limit} " + " ".join(map(str, prompt))) != [1]:
            raise RuntimeError("Rejected admission")
        out = []
        first = stream = prefix = None
        try:
            while True:
                if stop.is_set():
                    if self.rpc(f"C {rid}") != [1]:
                        raise RuntimeError("Missing cancellation")
                    reason = "cancelled"
                    break
                ticket, row = self.plan()
                if stream is None:
                    prefix = row[0]
                    emit(dict(type="start", prompt_tokens=len(prompt), cached_tokens=prefix,
                              stats=self.stats()))
                    stream = self.worker(str(self.file), row)
                    try:
                        token = next(stream)
                    except RuntimeError as exc:
                        # The SDK released the grant before launching the worker.
                        if not stop.is_set() or not str(exc).startswith("Connection closed by visitor"):
                            raise
                        token = 0  # The cancelled ticket is acknowledged without publication.
                else:
                    token = stream.send(row)
                if stop.is_set():
                    if self.rpc(f"C {rid}") != [1]:
                        raise RuntimeError("Missing in-flight cancellation")
                code, = self.rpc(f"D {rid} {ticket} {token} {int(token in self.eos)}")
                if code in (1, 2):
                    now = monotonic()
                    first = first or now
                    out.append(token)
                    elapsed = now - first
                    emit(dict(type="update", text=self.decode(out), completion_tokens=len(out),
                              rate=(len(out) - 1) / elapsed if elapsed else None, stats=self.stats()))
                if code in (2, 3, 4):
                    reason = {2: "length", 3: "cancelled", 4: "stop"}[code]
                    break
                if code not in (0, 1):
                    raise RuntimeError("Unexpected ticket result")
            stats = self.stats()
            if any(stats[k] for k in ("active", "waiting", "pinned", "committed")):
                raise RuntimeError("Unreleased request")
            if reason == "cancelled":
                self.reset()
                # Preserve the final zero-pin observation, without reporting the discarded cache.
                stats = {key: stats[key] for key in ("active", "waiting", "pinned", "committed")}
            else:
                # The next admission is forbidden until the GPU has exported every published slot.
                try:
                    stream.send(None)
                except StopIteration:
                    pass
                else:
                    raise RuntimeError("Worker did not finish")
            emit(dict(type="done", reason=reason, text=self.decode(out), prompt_tokens=len(prompt),
                      completion_tokens=len(out), cached_tokens=prefix, stats=stats))
        except BaseException:
            self.reset()
            raise
        finally:
            if stream is not None:
                stream.close()
