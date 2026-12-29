"""Validate the entire Auto plan before starting any network operations."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import re
from unicodedata import normalize

if __package__:
    from . import calculate, rates, weather
else:
    import calculate
    import rates
    import weather


PROMPT = """Choose tools for the latest message. Output only a JSON array of zero to four
[tool, query] string pairs. Return [] for ordinary chat, writing, questions you can answer
without tools or requests needing private context. No commentary. No private data.
Choose all independent calls needed. Never invent arguments or repeat calls.
calculate: decimal arithmetic, dates or units, e.g. "19 * 24", "12 mi to km", "2028-02-28 + 1 day".
local_time: local clock. weather: current conditions and two-day forecast. Use a city name.
currency: amount and ISO codes, e.g. "350 EUR to USD".
taxi: standard daytime Tokyo taxi estimate only. Give Tokyo, distance in km and target currency,
e.g. "Tokyo 5 km EUR". It includes conversion. No other call needed for the fare.
web_search: short public search terms. read_result: read a page by search terms.
Use at most one web_search OR read_result. Never give a URL.
Example for time and weather in Paris plus miles to km:
[["local_time","Paris"],["weather","Paris"],["calculate","3 mi to km"]]"""

WEB = ("web_search", "read_result")
CITY = ("local_time", "weather")
RATES = ("currency", "taxi")
UNSAFE = re.compile(
    r"@|://|\b(?:password|passphrase|secret|bearer|api[ _-]?key|access[ _-]?token)\b"
    r"|\b(?:sk-|hf_|ghp_|tvly-)[\w-]{5,}|(?:\d[ .()-]?){10}", re.I
)


class InvalidTurn(Exception):
    """A displayable error with no model or provider text."""


@dataclass(frozen=True)
class Call:
    tool: str
    query: str
    value: str | None = None

    def public(self):
        return dict(tool=self.tool, query=self.query)


def parse(text, reason, latest):
    # Pairs keep the grammar small and cannot contain duplicate object keys.
    error = "Invalid tool plan. Try a simpler question or choose a tool."
    if reason != "stop" or len(text) > 2048:
        raise InvalidTurn(error)
    try:
        rows = json.loads(text)
    except (ValueError, RecursionError):
        raise InvalidTurn(error) from None
    if not isinstance(rows, list) or len(rows) > 4:
        raise InvalidTurn(error)
    calls = []
    seen = set()
    web = False
    for row in rows:
        if not isinstance(row, list) or len(row) != 2 or not all(isinstance(s, str) for s in row):
            raise InvalidTurn(error)
        name, raw = row
        query = normalize("NFKC", raw).strip()
        if not 1 <= len(query) <= 200 or not query.isprintable() or "<" in query or ">" in query:
            raise InvalidTurn(error)
        key = name, " ".join(query.casefold().split())
        if key in seen:
            raise InvalidTurn(error)
        seen.add(key)
        if name in WEB + CITY and (UNSAFE.search(query) or UNSAFE.search(normalize("NFKC", latest))):
            raise InvalidTurn("External lookup blocked. Remove sensitive details or turn tools off.")
        value = None
        try:
            if name == "calculate":
                value = calculate.evaluate(query)
            elif name in CITY:
                weather.validate(query)
            elif name in RATES:
                rates.validate(name, query)
            elif name in WEB and not web:
                web = True
            else:
                raise InvalidTurn(error)
        except ValueError:
            raise InvalidTurn(error) from None
        calls.append(Call(name, query, value))
    return calls


def dispatch(calls, stopped, lookup):
    """Run at most one bounded job per provider. Reassemble in original order."""
    results = [None] * len(calls)
    groups = {}

    def fetch(group, items):
        if stopped():
            return
        pairs = [(c.tool, c.query) for _, c in items]
        if group == WEB:
            index, call = items[0]
            try:
                provider, sources = lookup.search(call.query, stopped, read=call.tool == "read_result")
            except lookup.SearchUnavailable:
                return
            if sources:
                results[index] = (provider, sources, [])
            return
        if group == CITY:
            rows = weather.batch(pairs, stopped)
            provider = "Open-Meteo"
        else:
            rows = rates.batch(pairs, stopped)
            provider = "Rates"
        for (index, _), row in zip(items, rows, strict=True):
            if row:
                text, links = (row, []) if group == CITY else row
                results[index] = (provider, [{"title": provider, "snippet": text}], links)

    for index, call in enumerate(calls):
        if call.tool == "calculate":
            results[index] = ("Calculator", [{"title": "Result", "snippet": call.value}], [])
        else:
            group = next(g for g in (WEB, CITY, RATES) if call.tool in g)
            groups.setdefault(group, []).append((index, call))
    if len(groups) == 1:
        fetch(*next(iter(groups.items())))
    elif groups:
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            jobs = [pool.submit(fetch, group, items) for group, items in groups.items()]
            for job in jobs:
                job.result()
    return results
