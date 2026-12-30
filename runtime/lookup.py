"""Single-hop search. Treat every returned field as untrusted data."""
from contextlib import closing
from email.utils import parsedate_to_datetime
from html import unescape
from http.client import HTTPSConnection, HTTPException
import json
import re
from threading import Lock, Thread
from time import monotonic, time
from unicodedata import normalize
from urllib.parse import urlencode, urlsplit

_MAX_BYTES = 65536
_BUDGET = 5.75
_HOSTS = {"Tavily": "api.tavily.com", "Wikipedia": "en.wikipedia.org"}
_AGENT = "RattleSGLChat/1.0 (+https://huggingface.co/spaces/PeaBrane/rattle-sgl)"
_DOMAIN = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}", re.ASCII | re.I)
_gate = Lock()
_busy = set()
_until = {}


class SearchUnavailable(Exception):
    def __init__(self):
        super().__init__("Search is temporarily unavailable.")


def _text(raw, limit):
    if not isinstance(raw, str):
        return ""
    text = normalize("NFKC", unescape(raw))
    text = re.sub(r"<[^<>]{0,256}>", "", text)
    text = "".join(c if c.isprintable() and c not in "<>" else " " for c in text)
    return " ".join(text.split())[:limit]


def _safe_link(url):
    if not isinstance(url, str) or len(url) > 512 or not url.startswith("https://"):
        return False
    if re.search(r"[^A-Za-z0-9._~/:?#&=+%,!$;()*-]|%(?![0-9a-fA-F]{2})|%(?:[01][0-9a-fA-F]|7[fF])", url):
        return False
    host = urlsplit(url).netloc
    return len(host) <= 253 and _DOMAIN.fullmatch(host) and not host.lower().endswith(
        (".local", ".localhost", ".internal")
    )


def _passage(raw, query):
    page = _text(raw, _MAX_BYTES)
    if len(page) <= 1400:
        return page
    terms = set(re.findall(r"\w+", query.casefold()))

    # Rank overlapping windows by distinct query terms, keeping the earliest tie.
    def window(start):
        end = start + 1400
        if start and page[start - 1] != " " and " " in page[start:start + 80]:
            start = page.index(" ", start) + 1
        if end < len(page) and " " in page[end - 80:end + 1]:
            end = page.rindex(" ", 0, end + 1)
        return page[start:end].strip()

    windows = (window(i) for i in range(0, len(page) - 700, 700))
    return max(windows, key=lambda s: len(terms.intersection(re.findall(r"\w+", s.casefold()))))


def _results(provider, data, query, read):
    if not isinstance(data, dict) or "error" in data:
        return []
    wiki = provider == "Wikipedia"
    source = data.get("query") if wiki else data
    key = ("pages" if read else "search") if wiki else "results"
    items = source.get(key) if isinstance(source, dict) else None
    if not isinstance(items, list):
        return []
    if wiki and read:
        # The generator's array order can differ from search rank.
        items = [p for p in items if isinstance(p, dict) and type(p.get("index")) is int
                 and p["index"] > 0 and "missing" not in p and "invalid" not in p]
        items.sort(key=lambda p: p["index"])
    found = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if wiki:
            page = item.get("pageid")
            if type(page) is not int or not 0 < page < 2**63:
                continue
            url = f"https://en.wikipedia.org/?curid={page}"
        else:
            url = item.get("url")
        if not _safe_link(url) or any(row["url"] == url for row in found):
            continue
        title = _text(item.get("title"), 120)
        if read:
            snippet = _passage(item.get("extract" if wiki else "raw_content"), query)
        else:
            snippet = _text(item.get("snippet" if wiki else "content"), 360)
        if title and snippet:
            found.append({"title": title, "url": url, "snippet": snippet})
        if len(found) == (1 if read else 3):
            break
    return found


def _backoff(value):
    try:
        if value.isdecimal():
            return max(60, float(value))
        return max(60, parsedate_to_datetime(value).timestamp() - time())
    except (ValueError, TypeError, OverflowError, OSError):
        return 60


def _request(provider, query, expired, read):
    headers = {"User-Agent": _AGENT, "Accept": "application/json"}
    if provider == "Tavily":
        headers["X-Tavily-Access-Mode"] = "keyless"
        headers["Content-Type"] = "application/json"
        method, path = "POST", "/search"
        params = {"query": query, "max_results": 3, "search_depth": "basic", "auto_parameters": False}
        if read:
            params.update(max_results=1, include_raw_content="text")
        body = json.dumps(params).encode()
    else:
        method, body = "GET", None
        params = {"action": "query", "format": "json"}
        if read:
            params.update(formatversion=2, generator="search", gsrlimit=3, gsrsearch=query,
                          prop="extracts", exintro=1, explaintext=1, exchars=1200, exlimit=3)
        else:
            params.update(list="search", srlimit=3, srprop="snippet", srsearch=query)
        path = "/w/api.php?" + urlencode(params)
    # Direct HTTPSConnection has no redirect handler, proxy, cookie jar or ambient auth.
    with closing(HTTPSConnection(_HOSTS[provider], timeout=2.25)) as conn:
        if expired():
            return []
        conn.connect()
        if expired():
            return []
        conn.request(method, path, body=body, headers=headers)
        with conn.getresponse() as response:
            if response.status == 429:
                delay = _backoff(response.getheader("Retry-After", ""))
                with _gate:
                    _until[provider] = monotonic() + delay
            if response.status != 200 or response.headers.get_content_type() != "application/json":
                return []
            raw = bytearray()
            while len(raw) <= _MAX_BYTES and not expired():
                chunk = response.read1(_MAX_BYTES + 1 - len(raw))
                if not chunk:
                    return _results(provider, json.loads(raw.decode("utf-8")), query, read)
                raw.extend(chunk)
    return []


def _attempt(provider, query, stopped, deadline, read):
    def expired():
        return monotonic() >= deadline or stopped()

    rows = []

    def run():
        try:
            rows.extend(_request(provider, query, expired, read))
        except (OSError, HTTPException, ValueError, RecursionError):
            pass
        finally:
            with _gate:
                _busy.remove(provider)

    with _gate:
        if provider in _busy or monotonic() < _until.get(provider, 0):
            return []
        _busy.add(provider)
    # Socket timeouts cannot bound DNS or a trickling peer. An abandoned worker
    # keeps the provider busy until it exits, even after caller cancellation.
    worker = Thread(target=run, daemon=True)
    try:
        worker.start()
    except RuntimeError:
        with _gate:
            _busy.remove(provider)
        return []
    while worker.is_alive() and not expired():
        worker.join(timeout=0.05)
    return [] if expired() else rows


def search(query: str, stopped, *, read=False) -> tuple[str, list[dict[str, str]]]:
    """Return up to three search snippets or, with read=True, one provider-sourced passage."""
    if (not isinstance(query, str) or len(query) > 200 or not query.isprintable()
            or not query.strip() or "<" in query or ">" in query or stopped()):
        raise SearchUnavailable()
    start = monotonic()
    with _gate:
        if start < _until.get("search", 0):
            raise SearchUnavailable()
        _until["search"] = start + 2
    for provider, budget in (("Tavily", 3.25), ("Wikipedia", _BUDGET)):
        if stopped() or monotonic() >= start + _BUDGET:
            break
        rows = _attempt(provider, query.strip(), stopped, start + min(budget, _BUDGET), read)
        if rows and not stopped():
            return provider, rows
    raise SearchUnavailable()
