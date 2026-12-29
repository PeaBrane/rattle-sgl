"""One serialized chat lane. The model can only advance a ticket issued by Rattle."""
import base64
from contextlib import closing
import hashlib
import lzma
import os
from pathlib import Path
import re
from selectors import DefaultSelector, EVENT_READ, EVENT_WRITE
import subprocess
from threading import Lock
from time import monotonic

from starlette.responses import StreamingResponse

PAGES, WIDTH, CHUNK = 80, 16, 128
MAX_PROMPT, MAX_OUTPUT = 1024, 128
NEMOTRON_OUTPUT = 384
THINKING = {"off": 0, "low": 48, "medium": 96, "high": 192}
CLOSE_THINK = 13
MAX_GENERATION = NEMOTRON_OUTPUT + max(THINKING.values()) + 1
PIPE_TIMEOUT = 2
MAX_REPLY = 16384
KEY = re.compile(r"[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}")
FIELDS = ("active", "waiting", "pinned", "cached", "hits", "free", "committed")
LIVE_FIELDS = ("active", "waiting")
RELEASE_FIELDS = (*LIVE_FIELDS, "pinned", "committed")
DIGEST = "89d679250cc4eae063fabb47091fe96ab45e2d1eca2e11215c1d2f266e9490b9"


class StopSignal:
    def __init__(self):
        self._lock = Lock()
        self._cancelled = self._finished = False
        self._deadline = None

    def remaining(self):
        # One producer across both passes. Start on the first token, after queuing.
        # Leave slack for initial prefill and teardown in the 35 s ZeroGPU grant.
        now = monotonic()
        if self._deadline is None:
            self._deadline = now + 28
        return self._deadline - now

    def set(self):
        with self._lock:
            if self._finished:
                return False
            self._cancelled = True
            return True

    def is_set(self):
        with self._lock:
            return self._cancelled

    def _finish(self):
        with self._lock:
            self._finished = True
            return self._cancelled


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


MAX_DOCUMENT = 128 * 1024


def validate(body, *, tools=(), nemotron=False):
    keys = {"id", "session", "messages", "max_tokens"}
    if nemotron and isinstance(body, dict) and "thinking" in body:
        level = body["thinking"]
        if not isinstance(level, str) or level not in THINKING:
            raise ValueError("Choose Off, Low, Medium or High thinking.")
        keys.add("thinking")
    if isinstance(body, dict) and "tool" in body:
        tool = body["tool"]
        if not isinstance(tool, str) or tool not in tools:
            raise ValueError("Choose a supported tool.")
        keys.add("tool")
        if tool == "search_document":
            text = body.get("document")
            if (not isinstance(text, str) or not text.strip() or "\0" in text
                    or len(text.encode("utf-8")) > MAX_DOCUMENT):
                raise ValueError("Choose a nonempty UTF-8 text file up to 128 KiB.")
            keys.add("document")
    if not isinstance(body, dict) or set(body) != keys:
        raise ValueError("Invalid chat request.")
    for key in ("id", "session"):
        if not isinstance(body[key], str) or not KEY.fullmatch(body[key]):
            raise ValueError("Invalid chat identifier.")
    limit = body["max_tokens"]
    maximum = NEMOTRON_OUTPUT if nemotron else MAX_OUTPUT
    if type(limit) is not int or not 1 <= limit <= maximum:
        raise ValueError(f"Choose between 1 and {maximum} output tokens.")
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


class Completion:
    """Split cumulative decoded text. The Nemotron prompt already opened <think>."""
    def __init__(self, decode, limit, level):
        self.decode = decode
        self.limit = limit
        self.budget = THINKING[level]
        self.reservation = limit + self.budget + int(bool(self.budget))
        self.tokens = []
        self.answer_start = None if self.budget else 0
        self.fields = {"text": ""}
        self.reasoning_end = None
        self.at_boundary = False

    @property
    def answer_full(self):
        return self.answer_start is not None and len(self.tokens) - self.answer_start >= self.limit

    def select(self, token, eos, remaining):
        if remaining <= 0:
            return token, "time"
        if self.answer_start is not None or token == CLOSE_THINK:
            return token, None
        # Prefer a sentence or line break within the last eight tokens. Never
        # borrow from the answer or extend the grant to wait for a boundary.
        left = self.budget - len(self.tokens)
        if token in eos:
            self.reasoning_end = "eos"
        elif remaining <= 10:
            self.reasoning_end = "time"
        elif left <= 0 or (left <= 8 and self.at_boundary):
            self.reasoning_end = "budget"
        else:
            return token, None
        # Commit the delimiter through the scheduler so the next forward sees it.
        return CLOSE_THINK, None

    def append(self, token):
        self.tokens.append(token)
        text = self.decode(self.tokens)
        if not self.budget:
            self.fields = {"text": text}
            return
        thought, closed, answer = text.partition("</think>")
        if closed and self.answer_start is None:
            self.answer_start = len(self.tokens) - int(bool(answer))
            self.reasoning_end = self.reasoning_end or "natural"
        if not closed:
            self.at_boundary = thought.rstrip(" \t").endswith(("\n", ".", "!", "?", "。", "！", "？"))
        # Withhold partial delimiters, including when forcing a close mid-tag.
        thought = thought.removeprefix("<think>")
        tail = thought.rfind("<")
        if tail >= 0 and any(tag.startswith(thought[tail:]) for tag in ("<think>", "</think>")):
            thought = thought[:tail]
        self.fields = dict(text=answer.lstrip(), reasoning=thought.strip(), thinking=not closed)
        if closed:
            self.fields["reasoning_end"] = self.reasoning_end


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
        proc, self.proc = self.proc, None
        backing, self.file = self.file, None
        try:
            if proc is not None:
                proc.stdin.close()
                proc.stdout.close()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1)
        finally:
            if backing is not None:
                backing.unlink(missing_ok=True)

    @staticmethod
    def _wait_for_pipe(selector, deadline):
        remaining = deadline - monotonic()
        if remaining <= 0 or not selector.select(remaining):
            raise TimeoutError("Scheduler pipe timed out")

    def rpc(self, cmd):
        deadline = monotonic() + PIPE_TIMEOUT
        payload = memoryview((cmd + "\n").encode("ascii"))
        answer = bytearray()
        write_fd = self.proc.stdin.fileno()
        read_fd = self.proc.stdout.fileno()
        with DefaultSelector() as ready:
            ready.register(write_fd, EVENT_WRITE)
            while payload:
                self._wait_for_pipe(ready, deadline)
                try:
                    payload = payload[os.write(write_fd, payload):]
                except BlockingIOError:
                    continue
            ready.unregister(write_fd)
            ready.register(read_fd, EVENT_READ)
            while b"\n" not in answer:
                self._wait_for_pipe(ready, deadline)
                try:
                    part = os.read(read_fd, 4096)
                except BlockingIOError:
                    continue
                if not part:
                    raise RuntimeError("Scheduler offline")
                answer.extend(part)
                if len(answer) > MAX_REPLY:
                    raise RuntimeError("Oversized scheduler reply")
        if answer.index(b"\n") != len(answer) - 1:
            raise RuntimeError("Unexpected scheduler reply")
        return list(map(int, answer.split()))

    def stats(self):
        return dict(zip(FIELDS, self.rpc("M"), strict=True))

    def live_stats(self, stats):
        if self.kv_bytes is None:
            return {key: stats[key] for key in LIVE_FIELDS}
        return stats

    def plan(self, capacity):
        batch, rid, ticket, start, n, count, *data = self.rpc("P")
        pages = data[:n]
        chunk = MAX_PROMPT if self.kv_bytes is None else CHUNK
        if (batch != 1 or rid != self.serial or count + n != len(data)
                or not 1 <= count <= chunk or not 0 <= start < start + count <= capacity * WIDTH
                or n != (start + count + WIDTH - 1) // WIDTH or len(set(pages)) != n
                or any(p < 0 or p >= capacity for p in pages)):
            raise RuntimeError("Invalid scheduler plan")
        return ticket, (start, pages, data[n:])

    def generate(self, session, prompt, limit, stop, emit, *, worker=None, intermediate=False,
                 thinking="off"):
        if intermediate and self.kv_bytes is not None:
            raise ValueError("Planning requires an isolated cold turn")
        self.serial += 1
        rid = self.serial
        cold = self.kv_bytes is None
        if thinking != "off" and (not cold or intermediate):
            raise ValueError("Thinking requires a Nemotron answer pass")
        completion = Completion(self.decode, limit, thinking)
        out = completion.tokens
        capacity = PAGES
        if cold:
            capacity = max(PAGES, (len(prompt) + completion.reservation + WIDTH - 1) // WIDTH)
        first = stream = None
        prefix = 0 if cold else None

        def publish(token, now, stats):
            nonlocal first
            first = first or now
            completion.append(token)
            elapsed = now - first
            emit(dict(type="update", **completion.fields, completion_tokens=len(out),
                      rate=(len(out) - 1) / elapsed if elapsed else None, stats=self.live_stats(stats)))

        try:
            init = ""
            if (cold or session != self.session or self.file is None or not self.file.is_file()
                    or self.file.stat().st_size != self.kv_bytes):
                self.reset()
                self.proc = subprocess.Popen([self.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             bufsize=0, env={})
                os.set_blocking(self.proc.stdin.fileno(), False)
                os.set_blocking(self.proc.stdout.fileno(), False)
                chunk = MAX_PROMPT if cold else CHUNK
                init = f"{capacity} {WIDTH} 1 {chunk}\n"
                if not cold:
                    self.file = self.binary.parent / f"kv-{rid}"
                    self.session = session
            if self.rpc(f"{init}S {rid} {completion.reservation} " + " ".join(map(str, prompt))) != [1]:
                raise RuntimeError("Rejected admission")
            while True:
                if stop.is_set():
                    if self.rpc(f"C {rid}") != [1]:
                        raise RuntimeError("Missing cancellation")
                    reason = "cancelled"
                    break
                ticket, row = self.plan(capacity)
                starting = stream is None
                if cold:
                    start, _, tokens = row
                    expected = (0, len(prompt)) if starting else (len(prompt) + len(out) - 1, 1)
                    if (start, len(tokens)) != expected:
                        raise RuntimeError("Invalid cold scheduler plan")
                if starting:
                    prefix = row[0]
                    emit(dict(type="start", prompt_tokens=len(prompt), cached_tokens=prefix,
                              stats=self.live_stats(self.stats())))
                    stream = (worker or self.worker)(None if cold else str(self.file), row)
                # An early reasoning close can leave unused reservation. Retire
                # the ticket without launching a forward past the answer limit.
                boundary = "length" if cold and completion.answer_full else None
                token = 0
                if not boundary and not stop.is_set():
                    try:
                        token = next(stream) if starting else stream.send(row)
                    except RuntimeError as exc:
                        if not stop.is_set() or not str(exc).startswith("Connection closed by visitor"):
                            raise
                cancelled = stop.is_set()
                if cancelled:
                    boundary = None
                    if self.rpc(f"C {rid}") != [1]:
                        raise RuntimeError("Missing in-flight cancellation")
                elif cold and not boundary:
                    token, boundary = completion.select(token, self.eos, stop.remaining())
                terminal = boundary is not None or token in self.eos
                code, = self.rpc(f"D {rid} {ticket} {token} {int(terminal)}")
                if (code == 3) != cancelled:
                    raise RuntimeError("Unexpected cancellation result")
                if boundary and code != 4:
                    raise RuntimeError("Unexpected stop result")
                if code == 1:
                    publish(token, monotonic(), self.stats())
                if code in (2, 3, 4):
                    ended = monotonic()
                    reason = {2: "length", 3: "cancelled", 4: boundary or "stop"}[code]
                    break
                if code != 1 and (code != 0 or cold):
                    raise RuntimeError("Unexpected ticket result")
            stats = self.stats()
            if any(stats[key] for key in RELEASE_FIELDS):
                raise RuntimeError("Unreleased request")
            finalization_error = None
            if stream is not None:
                worker, stream = stream, None
                try:
                    with closing(worker):
                        if reason != "cancelled" and not stop.is_set():
                            # Reuse requires completed export; cold workers also terminate here.
                            try:
                                worker.send(None)
                            except StopIteration:
                                pass
                            else:
                                raise RuntimeError("Worker did not finish")
                except Exception as exc:
                    finalization_error = exc
            # A Stop can win during the terminal acknowledgement, export or worker teardown.
            # The same public Stop signal also covers lookup and answer generation.
            cancelled = stop.is_set() if intermediate else stop._finish()
            if cancelled:
                reason = "cancelled"
            elif finalization_error is not None:
                raise finalization_error
            if reason == "cancelled" or cold:
                self.reset()
                # Preserve the final zero-pin observation, without reporting the discarded cache.
                stats = {key: stats[key] for key in RELEASE_FIELDS}
            if reason == "length" and code == 2:
                publish(token, ended, stats)
            fields = completion.fields.copy()
            if "thinking" in fields:
                fields["thinking"] = False
            emit(dict(type="done", reason=reason, **fields, prompt_tokens=len(prompt),
                      completion_tokens=len(out), cached_tokens=prefix, stats=stats))
        except BaseException:
            stop._finish()
            try:
                if stream is not None:
                    stream.close()
            finally:
                self.reset()
            raise
