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


PROMPT = """Route the latest user message to functions. Finish a JSON array, one pair of strings per operation.
Format [["name","input"],["name","input"]]. No Markdown, no explanation. For normal conversation return [].
Use each independent operation required, up to 4 calls. Do not disclose private data.
Allowed function names and example inputs:
local_time = Paris
weather = Paris
calculate = 243 * 79
currency = 350 EUR to GBP
taxi = Tokyo 7 km EUR  (standard Tokyo taxi estimate in target currency, conversion included)
web_search = latest public information
read_result = public search terms
Never supply URLs. Choose at most one of web_search or read_result.
Example: Time and weather in Madrid, and convert 12 mi to km.
Output: [["local_time","Madrid"],["weather","Madrid"],["calculate","12 mi to km"]]"""

WEB = ("web_search", "read_result")
CITY = ("local_time", "weather")
RATES = ("currency", "taxi")
UNSAFE = re.compile(
    r"@|://|\b(?:password|passphrase|secret|bearer|api[ _-]?key|access[ _-]?token)\b"
    r"|\b(?:sk-|hf_|ghp_|tvly-)[\w-]{5,}|(?:\d[ .()-]?){10}", re.I
)


# These shortcuts can only remove tool access. All actual calls need a validated plan.
_NO_TOOLS = re.compile(
    r"\b(?:no (?:tools?|web|search|browsing|internet)|(?:don't|don’t|do not|never) "
    r"(?:search|browse|look (?:it |this )?up|use (?:any |the )?(?:tools?|web|internet)))\b", re.I
)
_WRITING = re.compile(
    r"(?:(?:can|could|would|will) you )?(?:please )?"
    r"(?:write|rewrite|translate|compose|brainstorm|draft|paraphrase|proofread|rephrase|edit)\b", re.I
)
_LOOKUP = re.compile(
    r"\b(?:search|sources?|citations?|cite|look up|research|current|latest|forecast|weather|"
    r"local time|calculate|convert|exchange rate)\b", re.I
)


def direct_only(message):
    text = " ".join(normalize("NFKC", message).split())
    if _NO_TOOLS.search(text) or re.fullmatch(r"(?:hi|hello|hey|thanks|thank you)[!. ]*", text, re.I):
        return True
    return bool(_WRITING.match(text) and not _LOOKUP.search(text))


class InvalidTurn(Exception):
    """A displayable error with no model or provider text."""


@dataclass(frozen=True)
class Call:
    tool: str
    query: str
    value: str | None = None

    def public(self):
        return dict(tool=self.tool, query=self.query)


def parse(text, reason, latest, *, evaluate=True):
    # Pairs keep the grammar small and cannot contain duplicate object keys.
    if reason != "stop" or len(text) > 2048:
        raise InvalidTurn("The tool plan was cut short. Try fewer tasks.")
    try:
        rows = json.loads(text)
    except (ValueError, RecursionError):
        raise InvalidTurn("Auto returned malformed JSON. Choose a tool or try again.") from None
    if not isinstance(rows, list) or len(rows) > 4:
        raise InvalidTurn("Auto needs a list of up to four calls. Try fewer tasks.")
    calls = []
    seen = set()
    web = False
    for row in rows:
        if not isinstance(row, list) or len(row) != 2 or not all(isinstance(s, str) for s in row):
            raise InvalidTurn("Malformed tool call. Ask for one task or choose a tool.")
        name, raw = row
        query = normalize("NFKC", raw).strip()
        if not 1 <= len(query) <= 200 or not query.isprintable() or "<" in query or ">" in query:
            raise InvalidTurn("Tool inputs must be short, printable text.")
        key = name, " ".join(query.casefold().split())
        if key in seen:
            raise InvalidTurn("Auto repeated a call. Try asking for each item once.")
        seen.add(key)
        if name in WEB + CITY and (UNSAFE.search(query) or UNSAFE.search(normalize("NFKC", latest))):
            raise InvalidTurn("External lookup blocked. Remove sensitive details or turn tools off.")
        value = None
        try:
            if name == "calculate":
                if evaluate:
                    value = calculate.evaluate(query)
            elif name in CITY:
                weather.validate(query)
            elif name in RATES:
                rates.validate(name, query)
            elif name in WEB:
                if web:
                    raise InvalidTurn("Choose only one web search or page read per question.")
                web = True
            else:
                raise InvalidTurn("Auto requested an unsupported tool. Choose a tool instead.")
        except ValueError:
            if name == "calculate":
                raise InvalidTurn("I couldn’t verify the calculation. Try a specific expression or conversion.") from None
            if name in CITY:
                raise InvalidTurn("Please give the city name, optionally followed by the country.") from None
            if name == "taxi":
                raise InvalidTurn("Taxi estimates cover Tokyo’s 23 wards and journeys up to 20 km.") from None
            raise InvalidTurn("For currency conversion, give an amount and two currencies.") from None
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
