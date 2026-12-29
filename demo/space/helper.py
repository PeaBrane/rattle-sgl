"""One private socket per tool batch. Keep provider gates alive across turns."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from select import select
import socket
import subprocess
import sys
from time import monotonic
from unicodedata import normalize

if __package__:
    from . import lookup, toolplan, webtool
else:
    if __name__ == "__main__":
        # Isolated Python omits the script directory from its import path.
        sys.path.append(str(Path(__file__).resolve().parent))
    import lookup
    import toolplan
    import webtool


# Mirror the gateway's limits without loading its web stack in the isolated child.
MAX_DOCUMENT = 128 * 1024
MAX_REQUEST = 32768 + 2 * MAX_DOCUMENT


def _dispatch(body, stopped):
    mode, latest, rows = body["tool"], body["latest"], body["calls"]
    keys = {"tool", "latest", "calls"}
    if mode == "search_document":
        keys.add("document")
        document = body["document"]
        if (not isinstance(document, str) or not document.strip() or "\0" in document
                or len(document.encode()) > MAX_DOCUMENT):
            raise ValueError
    if (set(body) != keys or mode not in webtool.MODES or not isinstance(latest, str)
            or not latest.strip() or len(latest) > 4096 or "<|" in latest
            or not isinstance(rows, list) or not 1 <= len(rows) <= 4):
        raise ValueError
    latest.encode()
    if mode == "auto":
        if toolplan.direct_only(latest):
            raise ValueError
    elif len(rows) != 1 or rows[0]["tool"] != mode:
        raise ValueError
    for row in rows:
        query = row["query"]
        if (set(row) != {"tool", "query"} or not isinstance(row["tool"], str)
                or not isinstance(query, str) or not 1 <= len(query) <= 200
                or not query.isprintable() or "<" in query or ">" in query
                or normalize("NFKC", query).strip() != query):
            raise ValueError

    # Recheck the complete plan before any I/O. Apply Auto's privacy checks
    # to explicitly selected network tools too. Documents are local-only.
    if mode == "auto" or mode in toolplan.WEB + toolplan.CITY:
        pairs = [[row["tool"], row["query"]] for row in rows]
        calls = toolplan.parse(json.dumps(pairs, ensure_ascii=False), "stop", latest)
        if mode == "auto":
            return toolplan.dispatch(calls, stopped, lookup)
    if stopped():
        return
    provider, sources = webtool.execute(body, rows[0]["query"], stopped, lookup)
    if not sources:
        raise ValueError
    return [(provider, sources, [])]


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _receive(peer):
    deadline = monotonic() + 2
    raw = bytearray()
    while len(raw) < MAX_REQUEST:
        peer.settimeout(max(0, deadline - monotonic()))
        chunk = peer.recv(min(8192, MAX_REQUEST - len(raw)))
        if not chunk:
            break
        raw.extend(chunk)
        if b"\n" in chunk:
            if not raw.endswith(b"\n"):
                break
            return json.loads(raw.decode(), object_pairs_hook=_unique)
    raise ValueError


def _respond(peer, control):
    # The client leaves its write half open until the reply. EOF, extra
    # requests or loss of the parent cancel this batch, never a future one.
    def stopped():
        try:
            return bool(select([peer, control], [], [], 0)[0])
        except (OSError, ValueError):
            return True

    try:
        body = _receive(peer)
        if stopped():
            return
        results = _dispatch(body, stopped)
        response = json.dumps({"results": results}, ensure_ascii=False).encode()
    except Exception:
        # Provider errors and invalid input can contain private text.
        response = b'{"error":"Tool unavailable. Try another question or turn tools off."}'
    if not stopped():
        peer.settimeout(2)
        peer.sendall(response + b"\n")


def _run(listener):
    listener.listen(1)
    print("ready", flush=True)
    while sys.stdin not in select([listener, sys.stdin], [], [])[0]:
        try:
            with listener.accept()[0] as peer:
                _respond(peer, sys.stdin)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            continue


@contextmanager
def serve(path):
    """Start one keyless tool process for the gateway lifespan."""
    endpoint = Path(path)
    directory = endpoint.parent.stat()
    if directory.st_uid != os.getuid() or directory.st_mode & 0o077:
        raise ValueError("Tool socket requires a private directory.")
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(endpoint))
        try:
            fd = listener.fileno()
            command = [sys.executable, "-I", "-B", "-S", str(Path(__file__).resolve()), str(fd)]
            with subprocess.Popen(command, pass_fds=(fd,), env={}, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as child:
                listener.close()
                try:
                    if not select([child.stdout], [], [], 5)[0] or child.stdout.readline() != b"ready\n":
                        raise RuntimeError("Tool helper failed to start.")
                    yield child
                finally:
                    child.stdin.close()
                    try:
                        child.wait(3)
                    except subprocess.TimeoutExpired:
                        child.kill()
        finally:
            endpoint.unlink(missing_ok=True)


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as server:
        _run(server)
