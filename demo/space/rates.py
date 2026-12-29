"""Distance-only Tokyo taxi estimates and daily ECB reference conversions."""
from contextlib import closing
from datetime import UTC, date, datetime
from decimal import Decimal
from http.client import HTTPSConnection, HTTPException
import re
from threading import Lock, Thread
from time import monotonic
from xml.etree import ElementTree

if __package__:
    from .lookup import _backoff
else:  # The Space runs app.py directly.
    from lookup import _backoff

_FARES = "https://www.taxi-tokyo.or.jp/english/call/pricelist.html"
_ECB = "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html"
_CODES = frozenset((
    "EUR USD JPY CZK DKK GBP HUF PLN RON SEK CHF ISK NOK TRY AUD BRL CAD CNY "
    "HKD IDR ILS INR KRW MXN MYR NZD PHP SGD THB ZAR"
).split())
_AMOUNT = r"((?:\d{1,12}|\d{1,3}(?:,\d{3}){1,3})(?:\.\d{1,4})?)"
_TAXI = r"TOKYO(?:,? +JAPAN)?,? +(\d{1,2}(?:\.\d{1,3})?) *KM(?: +(?:(?:IN|TO) +)?([A-Z]{3}))?"
_CUBE = "{http://www.ecb.int/vocabulary/2002-08-01/eurofxref}Cube"
_MAX_BYTES = 16384
_BUDGET = 3.25
_gate = Lock()
_cached = None
_until = 0


def _parse(tool, query):
    if not isinstance(query, str) or len(query) > 80 or not query.isascii() or not query.isprintable():
        raise ValueError("Invalid currency or taxi query.")
    text = query.strip().upper()
    if tool == "currency":
        match = re.fullmatch(_AMOUNT + r" *([A-Z]{3}) +(?:TO|IN) +([A-Z]{3})", text)
        if match:
            amount, source, target = match.groups()
            amount = Decimal(amount.replace(",", ""))
            if amount > 0 and source != target and {source, target} <= _CODES:
                return amount, source, target, None
        raise ValueError("Use a positive amount and two distinct ECB currencies, e.g. 5000 JPY to USD.")
    if tool == "taxi":
        match = re.fullmatch(_TAXI, text)
        if match:
            km = Decimal(match[1])
            target = match[2] or "JPY"
            if 0 < km <= 20 and target in _CODES:
                # Tokyo 23 wards, upper tariff from 2026-04-20. The 20 km cap
                # keeps the fare below the 9,000 JPY discount threshold.
                extra = max(0, int(km * 1000) - 1000)
                return 500 + 100 * ((extra + 231) // 232), "JPY", target, km
        raise ValueError("Use Tokyo, 0.001–20 km and an optional ECB currency, e.g. Tokyo 10 km USD.")
    raise ValueError("Unsupported rate tool.")


def validate(tool, query):
    """Check the whole input without touching the network or shared state."""
    _parse(tool, query)


def _fresh(day):
    # Allow long weekends and TARGET holidays. Always show the actual fixing date.
    return 0 <= (datetime.now(UTC).date() - day).days <= 5


def _decode(raw):
    # Only the small UTF-8 feed. Reject DTDs and entity references before parsing.
    text = raw.decode("utf-8")
    if "<!" in text or "&" in text or "\x00" in text:
        raise ValueError
    root = ElementTree.fromstring(text)
    if root.tag != "{http://www.gesmes.org/xml/2002-08-01}Envelope":
        raise ValueError
    table, = root.findall(_CUBE)
    row, = table
    if row.tag != _CUBE or not re.fullmatch(r"\d{4}-\d\d-\d\d", row.get("time", "")):
        raise ValueError
    day = date.fromisoformat(row.get("time"))
    if not _fresh(day) or not 1 <= len(row) <= 64:
        raise ValueError
    quotes = {"EUR": Decimal(1)}
    for item in row:
        code, value = item.get("currency", ""), item.get("rate", "")
        if (item.tag != _CUBE or len(item) or code in quotes or not re.fullmatch("[A-Z]{3}", code)
                or not re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,8})?", value) or Decimal(value) <= 0):
            raise ValueError
        quotes[code] = Decimal(value)
    return day, quotes


def _fetch(expired):
    global _until
    with closing(HTTPSConnection("www.ecb.europa.eu", timeout=2.25)) as conn:
        if expired():
            return None
        conn.connect()
        if expired():
            return None
        conn.request("GET", "/stats/eurofxref/eurofxref-daily.xml")
        with conn.getresponse() as response:
            if response.status == 429:
                _until = monotonic() + _backoff(response.getheader("Retry-After", ""))
            if response.status != 200 or response.headers.get_content_type() not in ("text/xml", "application/xml"):
                return None
            raw = bytearray()
            while len(raw) <= _MAX_BYTES and not expired():
                chunk = response.read1(_MAX_BYTES + 1 - len(raw))
                if not chunk:
                    return _decode(raw)
                raw.extend(chunk)
    return None


def _snapshot(stopped):
    global _until, _cached
    start = monotonic()
    if stopped() or not _gate.acquire(blocking=False):
        return None
    if start < _until:
        cached = _cached
        _gate.release()
        return cached if cached and _fresh(cached[0]) else None
    _until, _cached = start + 60, None
    result = None

    def expired():
        return monotonic() >= start + _BUDGET or stopped()

    def run():
        global _until, _cached
        nonlocal result
        try:
            result = _fetch(expired)
            if result and not expired():
                _until, _cached = monotonic() + 900, result
        except (OSError, HTTPException, ValueError, ElementTree.ParseError):
            pass
        finally:
            _gate.release()

    # DNS can outlast a socket timeout. Only the worker can release its slot.
    try:
        worker = Thread(target=run, daemon=True)
        worker.start()
    except RuntimeError:
        _gate.release()
        return None
    while worker.is_alive() and not expired():
        worker.join(timeout=0.05)
    return None if expired() else result


def _report(snapshot, amount, source, target, km):
    links = []
    text = f"{amount:,} {source}"
    if km is not None:
        links.append({"title": "Tokyo Hire-Taxi Association fares", "url": _FARES})
        text = f"Tokyo (23 wards), {km} km · {text}"
    if source != target:
        if snapshot and source in snapshot[1] and target in snapshot[1]:
            day, quotes = snapshot
            value = amount * quotes[target] / quotes[source]
            display = f"{value:,.2f}" if value >= Decimal("0.01") else "under 0.01"
            text += f" ≈ {display} {target} (ECB reference, {day})"
            links.append({"title": "European Central Bank reference rates", "url": _ECB})
        elif km is None:
            return None
        else:
            text += f" ({target} conversion unavailable)"
    if km is not None:
        text += (". Standard daytime taxi planning estimate at the upper tariff from 2026-04-20. "
                 "Excludes slow traffic, waiting, surcharges, tolls and fees")
    return text + ".", links


def batch(calls, stopped):
    """Return one result or None per call, sharing a single dated FX snapshot."""
    if not isinstance(calls, list) or len(calls) > 4 or any(
            not isinstance(call, tuple) or len(call) != 2 for call in calls):
        raise ValueError("Expected up to four currency or taxi calls.")
    parsed = [_parse(*call) for call in calls]
    snapshot = _snapshot(stopped) if any(src != dst for _, src, dst, _ in parsed) else None
    return [None] * len(parsed) if stopped() else [_report(snapshot, *args) for args in parsed]
