"""One private agent process per Nemotron turn, with a bounded NDJSON stream."""
from collections import deque
import json
import os
from selectors import DefaultSelector, EVENT_READ, EVENT_WRITE
import subprocess
from time import monotonic

if __package__:
    from .chat import MAX_GENERATION
    from .provider import Provider, answer_text
    from .webtool import InvalidTurn
else:
    from chat import MAX_GENERATION
    from provider import Provider, answer_text
    from webtool import InvalidTurn


TIMEOUT = 130
STOP_GRACE = 3
MAX_LINE = 64 * 1024
MAX_REPLY = 1024 * 1024
TOOL_ERROR = "Tool request failed. Try a shorter question or turn tools off."


class Stream:
    """Join private token measurements to text committed by the agent."""

    def __init__(self, stop, emit, thinking):
        self.stop, self.emit = stop, emit
        self.pending = deque()
        self.final = None
        self.thinking = thinking
        self.text = self.reasoning = ""
        self.visible = {"text": "", "completion_tokens": 0}

    def observe(self, frame):
        # Called by the provider before writing the corresponding SSE delta.
        if frame["type"] == "update":
            if frame["completion_tokens"] > MAX_GENERATION:
                raise RuntimeError("Too many provider updates")
            self.pending.append(frame)
        elif frame["type"] == "done":
            self.final = frame
        elif frame["type"] in ("start", "search") and not self.stop.is_set():
            self.emit(frame)

    def consume(self, frame):
        kind = frame["type"]
        if kind == "reasoning" and self.thinking:
            self.reasoning += frame["delta"]
        elif kind == "reasoning_done":
            self.thinking = False
        elif kind == "delta":
            self.thinking = False
            self.text += frame["delta"]
        else:
            raise RuntimeError("Invalid agent delta")
        self.flush()

    def flush(self):
        # Some tokens add no text (e.g. partial UTF-8). Keep their observations
        # in order even when one agent delta spans several token boundaries.
        while self.pending and not self.stop.is_set():
            meta = self.pending[0]
            n, r = meta["text_length"], meta["reasoning_length"]
            if n > len(self.text) or r > len(self.reasoning) or (self.thinking and not meta["thinking"]):
                return
            self.pending.popleft()
            self.visible = dict(text=self.text[:n], completion_tokens=meta["completion_tokens"])
            if "thinking" in meta:
                self.visible.update(reasoning=self.reasoning[:r], thinking=meta["thinking"])
                if "reasoning_end" in meta:
                    self.visible["reasoning_end"] = meta["reasoning_end"]
            self.emit(dict(type="update", **self.visible, rate=meta["rate"], stats=meta["stats"]))

    def finish(self, cancelled, reason=None):
        frame = dict(self.visible, type="done", reason="cancelled")
        if "thinking" in frame:
            frame["thinking"] = False
        if self.final:
            for field in ("stats", "prompt_tokens", "cached_tokens"):
                frame[field] = self.final[field]
        if not cancelled:
            if (not self.final or self.pending or self.final["reason"] not in ("stop", "time", "length")
                    or reason != ("length" if self.final["reason"] == "time" else self.final["reason"])
                    or self.final["completion_tokens"] != frame["completion_tokens"]
                    or self.final["text_length"] != len(self.text)
                    or self.final["reasoning_length"] != len(self.reasoning)
                    or (frame["text"] != self.text and frame["text"] != answer_text(self.text, final=False))
                    or frame.get("reasoning", "") != self.reasoning):
                raise RuntimeError("Incomplete agent reply")
            # A literal comparison can become unambiguous only on the final
            # frame. It still requires the agent's committed delta and length.
            frame["text"] = self.text
            frame["reason"] = self.final["reason"]
        self.emit(frame)


def exchange(proc, request, stream):
    payload = memoryview(json.dumps(request, ensure_ascii=False).encode() + b"\n")
    deadline = monotonic() + TIMEOUT
    terminal = None
    remaining = MAX_REPLY
    buf = bytearray()
    os.set_blocking(proc.stdin.fileno(), False)
    with DefaultSelector() as ready:
        ready.register(proc.stdout, EVENT_READ)
        ready.register(proc.stdin, EVENT_WRITE)
        while True:
            if stream.stop.is_set() and not proc.stdin.closed:
                # EOF is the bridge's Stop command, including midway through a document.
                deadline = monotonic() + STOP_GRACE
                if payload:
                    ready.unregister(proc.stdin)
                proc.stdin.close()
            if monotonic() >= deadline:
                raise TimeoutError("Agent timed out")
            for event, mask in ready.select(0.05):
                if mask == EVENT_WRITE:
                    try:
                        payload = payload[os.write(event.fd, payload):]
                    except BlockingIOError:
                        continue
                    if not payload:
                        ready.unregister(proc.stdin)
                    continue
                part = os.read(event.fd, 8192)
                if not part:
                    if proc.wait(timeout=STOP_GRACE) or buf or terminal is None:
                        raise RuntimeError("Agent disconnected")
                    return terminal
                remaining -= len(part)
                if remaining < 0:
                    raise RuntimeError("Oversized agent reply")
                buf.extend(part)
                while b"\n" in buf:
                    line, _, buf = buf.partition(b"\n")
                    if terminal is not None or len(line) > MAX_LINE:
                        raise RuntimeError("Invalid agent frame")
                    frame = json.loads(line)
                    if frame["type"] in ("done", "error"):
                        terminal = frame
                        if payload and not proc.stdin.closed:
                            ready.unregister(proc.stdin)
                        proc.stdin.close()
                        deadline = monotonic() + STOP_GRACE
                    elif not stream.stop.is_set():
                        stream.consume(frame)
                if len(buf) > MAX_LINE:
                    raise RuntimeError("Oversized agent reply")


def run(lane, tokenizer, body, stop, emit, binaries, socket_path, model, *, abort=None):
    """Run under the visitor's ZeroGPU context. Retire the lane before terminal publication."""
    binary, controller = binaries
    stream = Stream(stop, emit, body.get("thinking", "off") != "off")
    if stop.is_set():
        return stream.finish(stop._finish())
    try:
        with Provider(lane, tokenizer, stop, stream.observe, abort=abort) as provider:
            request = {k: body[k] for k in ("session", "messages", "max_tokens", "thinking", "tool", "document")
                       if k in body}
            request.update(model=model, controller=str(controller), base_url=provider.base_url, key=provider.key)
            with subprocess.Popen([binary, socket_path], env={}, bufsize=0, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
                try:
                    terminal = exchange(proc, request, stream)
                finally:
                    provider.closed.set()
                    if proc.poll() is None:
                        proc.kill()
        if terminal["type"] == "error":
            if terminal.get("message") == TOOL_ERROR:
                raise InvalidTurn(TOOL_ERROR)
            if stream.final and stream.final["text_length"] == len(stream.text) and not stream.text.strip():
                if stream.final["reason"] == "time":
                    raise InvalidTurn("GPU time ran out before an answer. Try a shorter question or less thinking.")
                # The pinned bridge predates the dedicated empty-answer error.
                if terminal.get("message") in ("empty_answer", "Model request failed. Please try again."):
                    raise InvalidTurn("The model returned no answer. Try rephrasing or reducing thinking.")
            raise RuntimeError("Agent failed")
        stream.thinking = False
        stream.flush()
    except Exception:
        if not stop._finish():
            raise
        return stream.finish(True)
    stream.finish(stop._finish(), terminal.get("reason"))
