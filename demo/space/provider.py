"""One serialized, loopback-only OpenAI stream endpoint per Space turn."""
from contextvars import copy_context
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import re
import secrets
from select import POLLIN, poll
from threading import Event, Thread
from time import time

if __package__:
    from . import chat, toolplan, webtool
else:
    import chat
    import toolplan
    import webtool


THINK_MARKER = re.compile(r"<\s*/?\s*think(?=[/>]|\s+\S)", re.I)


def answer_text(text, final):
    """Reserve Nemotron's delimiters even with thinking off or after a close."""
    if THINK_MARKER.search(text):
        raise webtool.InvalidTurn("The model sent an unexpected reasoning tag. Please retry.")
    # Decode is cumulative. Hold a possible marker until disambiguated, even
    # when the opening bracket and every subsequent letter arrive separately.
    start = text.rfind("<")
    if start >= 0:
        tail = text[start + 1:].strip().removeprefix("/").lstrip().lower()
        # At EOF a short prefix may be a literal comparison such as x < t.
        if "think".startswith(tail) and (not final or tail == "think"):
            return text[:start]
    return text


class RequestStop:
    """Only the harness can finalize the visitor's Stop signal."""
    def __init__(self, server, peer):
        self.stop = server.stop
        self.remaining = self.stop.remaining
        self.closed = server.closed
        self.reader = poll()
        self.reader.register(peer, POLLIN)

    def is_set(self):
        # One fully read POST per connection. EOF or pipelining cancels the pass.
        if self.reader.poll(0):
            self.closed.set()
        return self.closed.is_set() or self.stop.is_set()

    def _finish(self):
        return self.is_set()


class Handler(BaseHTTPRequestHandler):
    timeout = 2

    def log_message(self, *args):
        pass

    def do_POST(self):
        server = self.server
        auth = self.headers.get_all("Authorization", [])
        if len(auth) != 1 or not secrets.compare_digest(auth[0].encode(), b"Bearer " + server.key.encode()):
            return self.send_error(401)
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        if server.finished or server.closed.is_set() or server.stop.is_set():
            return self.send_error(409)
        try:
            length, = self.headers.get_all("Content-Length", [])
            if "Transfer-Encoding" in self.headers or not length.isdecimal() or not 0 < int(length) <= 131072:
                return self.send_error(413)
            raw = self.rfile.read(int(length))
            body = json.loads(raw.decode("utf-8"))
            if (len(raw) != int(length) or not isinstance(body, dict) or body.get("stream") is not True
                    or not isinstance(body.get("model"), str)):
                return self.send_error(400)
        except (ValueError, RecursionError):
            return self.send_error(400)

        stop = RequestStop(server, self.connection)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        envelope = dict(id="chatcmpl-" + secrets.token_hex(12), object="chat.completion.chunk",
                        model=body["model"], created=int(time()))

        def write(data):
            if not stop.is_set():
                try:
                    self.wfile.write(b"data: " + data + b"\n\n")
                except OSError:
                    server.closed.set()

        def send(delta, reason=None):
            choice = dict(index=0, delta=delta, finish_reason=reason)
            write(json.dumps(dict(envelope, choices=[choice]), ensure_ascii=False).encode())

        try:
            send({"role": "assistant"})
            reason = server.complete(body, send, stop)
            if reason:
                send({}, reason)
                write(b"[DONE]")
        except Exception as exc:
            # Surface quota/validation errors in the owning visitor context only.
            server.error = exc
            server.finished = True
            write(b'{"error":{"message":"Inference interrupted."}}')


class Provider(HTTPServer):
    def __init__(self, lane, tokenizer, stop, emit, *, abort=None):
        super().__init__(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server_port}/v1"
        self.key = secrets.token_urlsafe(32)
        self.lane, self.tokenizer = lane, tokenizer
        self.stop, self.emit = stop, emit
        self.grant = webtool.Grant(lane.worker)
        self.plan = self.error = None
        self.finished = False
        self.closed = abort if abort is not None else Event()

    def handle_error(self, request, client_address):
        # Never log request data, capabilities or worker exception details.
        pass

    def __enter__(self):
        self.thread = Thread(target=copy_context().run, args=(self.serve,))
        self.thread.start()
        return self

    def serve(self):
        try:
            self.serve_forever(poll_interval=0.02)
        finally:
            try:
                self.grant.close()
            except Exception as exc:
                self.error = self.error or exc

    def __exit__(self, *args):
        self.closed.set()
        self.shutdown()
        self.thread.join()
        self.server_close()
        if self.error is not None:
            raise self.error from None

    def complete(self, body, send, stop):
        phase, tool = body.get("rattle_phase", "answer"), body.get("rattle_tool", "off")
        level, limit = body.get("thinking", "off"), body.get("max_tokens")
        messages = body.get("messages")
        cold = self.lane.kv_bytes is None
        if (phase not in ("plan", "answer") or not isinstance(tool, str)
                or (tool != "off" and (not cold or tool not in webtool.MODES))
                or not isinstance(level, str) or level not in chat.THINKING or (not cold and level != "off")
                or type(limit) is not int or not 1 <= limit <= (chat.NEMOTRON_OUTPUT if cold else chat.MAX_OUTPUT)
                or not isinstance(messages, list) or not messages):
            raise webtool.InvalidTurn("Invalid model request.")
        if phase == "plan":
            if self.plan is not None or tool == "off" or level != "off":
                raise webtool.InvalidTurn("Unexpected planning pass.")
            return self.planning(messages, tool, min(128, limit), send, stop)
        if (self.plan is None) != (tool == "off"):
            raise webtool.InvalidTurn("Missing or mismatched tool plan.")
        prompt = self.answer_prompt(messages, tool, level != "off")
        if len(prompt) > chat.MAX_PROMPT:
            raise webtool.InvalidTurn("No room for chat history. Try a shorter chat.")
        session = body.get("rattle_session") or secrets.token_hex(16)
        return self.answer(session, prompt, limit, level, send, stop)

    def planning(self, messages, tool, limit, send, stop):
        prompt = webtool.prompt_ids(self.tokenizer, messages, tool=tool)
        if len(prompt) > chat.MAX_PROMPT:
            raise webtool.InvalidTurn("No room for planning. Try a shorter question.")
        final = {}

        def hold(frame):
            if frame["type"] == "update" and frame["completion_tokens"] == 1:
                self.emit(dict(type="search", phase="planning"))
            if frame["type"] == "done":
                final.update(frame)

        self.lane.generate(None, prompt, limit, stop, hold, worker=self.grant.steps, intermediate=True)
        if stop.is_set():
            return None
        text = webtool.call_prefix(tool) + final["text"]
        if tool == "auto":
            calls = toolplan.parse(text, final["reason"], messages[-1]["content"], evaluate=False)
        else:
            calls = [toolplan.Call(tool, webtool.query_from(text, final["reason"], tool))]
        self.plan = (messages, tool, calls)
        if not calls:
            return "stop"
        if tool == "auto":
            self.emit(dict(type="search", phase="batch", calls=[call.public() for call in calls]))
        else:
            self.emit(dict(type="search", phase="searching", query=calls[0].query))
        send({"tool_calls": [
            dict(index=i, id=f"call{i+1}", type="function",
                 function=dict(name=call.tool, arguments=json.dumps({"query": call.query})))
            for i, call in enumerate(calls)
        ]})
        return "tool_calls"

    def answer_prompt(self, messages, tool, thinking):
        if self.plan is None:
            return webtool.prompt_ids(self.tokenizer, messages, thinking=thinking)
        history, expected, calls = self.plan
        if tool != expected or messages[:len(history)] != history:
            raise webtool.InvalidTurn("Mismatched tool history.")
        if not calls:
            if messages != history:
                raise webtool.InvalidTurn("Unexpected tool results.")
            self.emit(dict(type="search", phase="direct"))
            return webtool.prompt_ids(self.tokenizer, history, thinking=thinking)
        results = joined_results(messages[len(history):], calls)
        if tool == "auto":
            prompt, rows = webtool.auto_prompt(self.tokenizer, history, calls, results, chat.MAX_PROMPT,
                                               thinking=thinking)
            self.emit(dict(type="search", phase="results", results=rows))
        else:
            if not results[0] or not results[0][1]:
                raise webtool.InvalidTurn("No sources found. Try a more specific question.")
            provider, sources, _ = results[0]
            prompt, data = webtool.response_prompt(self.tokenizer, history, tool, calls[0].query,
                                                   sources, chat.MAX_PROMPT, thinking=thinking)
            self.emit(webtool.evidence(provider, calls[0].query, sources, data))
        return prompt

    def answer(self, session, prompt, limit, level, send, stop):
        previous = {"text": "", "reasoning": ""}
        thinking = level != "off"
        reason = None

        def publish(frame):
            nonlocal thinking, reason
            if frame["type"] == "start":
                self.emit(frame)
                return
            if self.lane.kv_bytes is None:
                frame = dict(frame, text=answer_text(frame["text"], frame["type"] == "done"))
            if self.plan and self.plan[2] and webtool.MARKER.search(frame["text"]):
                raise webtool.InvalidTurn("The answer cannot start a second round of tool calls.")
            delta = {}
            metadata = frame.copy()
            for field, wire in (("reasoning", "reasoning_content"), ("text", "content")):
                value = metadata.pop(field, "")
                prefix = previous[field]
                if not value.startswith(prefix):
                    raise webtool.InvalidTurn("The model revised already streamed text.")
                if value != prefix:
                    delta[wire] = value[len(prefix):]
                previous[field] = value
                metadata[field + "_length"] = len(value)
            if thinking and not frame.get("thinking"):
                thinking = False
                delta["rattle_reasoning_done"] = True
            self.emit(metadata)
            if delta:
                send(delta)
            if frame["type"] == "done":
                reason = frame["reason"]

        def checked_publish(frame):
            if self.error is not None:
                return
            try:
                publish(frame)
            except webtool.InvalidTurn as exc:
                # Fence the private stream and let the lane retire its request
                # before surfacing the validation error to the visitor.
                self.error = exc
                self.closed.set()

        worker = self.grant.steps if self.plan else None
        self.lane.generate(session, prompt, limit, stop, checked_publish, worker=worker, thinking=level)
        self.finished = True
        if stop.is_set():
            return None
        return "length" if reason == "time" else reason


def joined_results(messages, calls):
    """Nemotron renders tool output positionally. Check IDs and arguments first."""
    try:
        assistant, *rows = messages
        if assistant["role"] != "assistant":
            raise ValueError
        results = []
        for i, (call, item, row) in enumerate(zip(calls, assistant["tool_calls"], rows, strict=True), 1):
            if (item["id"] != f"call{i}" or item["type"] != "function"
                    or item["function"]["name"] != call.tool
                    or json.loads(item["function"]["arguments"]) != {"query": call.query}
                    or row["role"] != "tool" or row["tool_call_id"] != item["id"]):
                raise ValueError
            result = json.loads(row["content"])
            if result is not None and (not isinstance(result, list) or len(result) != 3):
                raise ValueError
            results.append(result)
        return results
    except (KeyError, TypeError, ValueError, RecursionError):
        raise webtool.InvalidTurn("Mismatched tool results.") from None
