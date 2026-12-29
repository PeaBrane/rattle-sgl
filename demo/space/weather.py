"""Keyless Open-Meteo lookups for the noncommercial demo."""
from collections import deque
from contextlib import closing
from datetime import datetime, timedelta
from http.client import HTTPSConnection, HTTPException
import json
import re
from threading import Lock, Thread
from time import monotonic
from unicodedata import category, normalize
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

if __package__:
    from .lookup import _backoff
else:  # The Space runs app.py directly.
    from lookup import _backoff

DESCRIPTION = ("Get local time or current weather and a two-day forecast. "
               "Use only a city or city, country (e.g. Kyoto, Japan). No addresses.")
_ERROR = "City lookup unavailable. Try a city and country again later."
_BUDGET = 5.5
_MAX_BYTES = 16384
_ENDPOINTS = {
    "city": ("geocoding-api.open-meteo.com", "/v1/search"),
    "weather": ("api.open-meteo.com", "/v1/forecast"),
}
_CODES = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "icy fog",
    51: "light drizzle", 53: "drizzle", 55: "dense drizzle", 56: "freezing drizzle",
    57: "dense freezing drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
    66: "freezing rain", 67: "heavy freezing rain", 71: "light snow", 73: "snow",
    75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
    82: "violent showers", 85: "snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 97: "heavy thunderstorm",
    99: "thunderstorm with heavy hail",
}
_gate = Lock()
_calls = deque()
_until = 0


class _RateLimited(ValueError):
    pass


def _name(value):
    if not isinstance(value, str) or not 2 <= len(value) <= 80 or not value[0].isalpha():
        raise ValueError(_ERROR)
    if any(not (c.isalpha() or category(c).startswith("M") or c in " -'’")
           for c in value.replace(". ", " ")):
        raise ValueError(_ERROR)
    return value


def _number(value, limit):
    if type(value) not in (float, int) or not -limit <= value <= limit:
        raise ValueError(_ERROR)
    return value


def _get(endpoint, params, expired):
    global _until
    host, path = _ENDPOINTS[endpoint]
    if expired():
        raise ValueError(_ERROR)
    with closing(HTTPSConnection(host, timeout=2.25)) as conn:
        conn.connect()
        if expired():
            raise ValueError(_ERROR)
        conn.request("GET", path + "?" + urlencode(params))
        with conn.getresponse() as response:
            if response.status == 429:
                _until = monotonic() + _backoff(response.getheader("Retry-After", ""))
                raise _RateLimited(_ERROR)
            if response.status != 200 or response.headers.get_content_type() != "application/json":
                raise ValueError(_ERROR)
            raw = bytearray()
            while len(raw) <= _MAX_BYTES and not expired():
                chunk = response.read1(_MAX_BYTES + 1 - len(raw))
                if not chunk:
                    data = json.loads(raw.decode("utf-8"))
                    if isinstance(data, dict) and "error" not in data:
                        return data
                    break
                raw.extend(chunk)
    raise ValueError(_ERROR)


def _reports(params, with_weather, expired):
    place = _get("city", params, expired)["results"][0]
    location = f"{_name(place['name'])}, {_name(place['country'])}"
    key = place["timezone"]
    if len(key) > 64 or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_+-]*(?:/[A-Za-z0-9_+-]+){0,2}", key):
        raise ValueError(_ERROR)
    zone = ZoneInfo(key)
    now = datetime.now(zone)
    marker = "AM" if now.hour < 12 else "PM"
    yield "local_time", f"{location} · {now:%Y-%m-%d %I:%M} {marker} ({key}, UTC{now:%z})."
    if not with_weather or expired():
        return
    data = _get("weather", {
        "latitude": _number(place["latitude"], 90), "longitude": _number(place["longitude"], 180),
        "timezone": key, "forecast_days": 2, "temperature_unit": "celsius",
        "current": "temperature_2m,weather_code",
        "daily": "temperature_2m_min,temperature_2m_max,weather_code",
    }, expired)
    parts = [f"{location} · {now:%Y-%m-%d %H:%M} ({key}, UTC{now:%z})."]
    current, daily = data["current"], data["daily"]
    stamp = datetime.fromisoformat(current["time"])
    if abs(stamp - now.replace(tzinfo=None)) > timedelta(hours=2):
        raise ValueError(_ERROR)
    temp = _number(current["temperature_2m"], 120)
    sky = _CODES[_number(current["weather_code"], 99)]
    parts.append(f"CURRENT (model estimate at {stamp:%H:%M}) {temp:g} °C, {sky}.")
    for i in range(2):
        day = (now.date() + timedelta(days=i)).isoformat()
        if daily["time"][i] != day:
            raise ValueError(_ERROR)
        low = _number(daily["temperature_2m_min"][i], 120)
        high = _number(daily["temperature_2m_max"][i], 120)
        if low > high:
            raise ValueError(_ERROR)
        sky = _CODES[_number(daily["weather_code"][i], 99)]
        parts.append(f"{day} forecast, {sky}, low {low:g} °C, high {high:g} °C.")
    yield "weather", " ".join(parts)


def validate(query: str) -> dict:
    """Build geocoding parameters without network or quota use."""
    if not isinstance(query, str) or len(query) > 96 or not query.isprintable():
        raise ValueError(_ERROR)
    city, comma, country = " ".join(normalize("NFKC", query).split()).partition(",")
    params = {"name": _name(city.strip()), "count": 1}
    if comma:
        country = _name(country.strip())
        if re.fullmatch("[A-Za-z]{2}", country):
            params["countryCode"] = country.upper()
        else:
            params["name"] += ", " + country
    return params


def batch(calls: list[tuple[str, str]], stopped) -> list[str | None]:
    """Validate the entire plan, then share one deadline and one geocode per city."""
    global _until
    start = monotonic()
    deadline = start + _BUDGET
    if not isinstance(calls, list) or len(calls) > 4:
        raise ValueError(_ERROR)
    plan, cities, forecasts = [], {}, set()
    for item in calls:
        if not isinstance(item, tuple) or len(item) != 2 or item[0] not in ("weather", "local_time"):
            raise ValueError(_ERROR)
        tool, query = item
        params = validate(query)
        key = (params["name"].casefold(), params.get("countryCode"))
        cities.setdefault(key, params)
        if tool == "weather":
            forecasts.add(key)
        plan.append((tool, key))

    def expired():
        return monotonic() >= deadline or stopped()

    missing = [None] * len(plan)
    results = {}

    def run():
        try:
            for key, params in cities.items():
                if expired():
                    break
                try:
                    for tool, report in _reports(params, key in forecasts, expired):
                        if not expired() and len(report) <= 600:
                            results[tool, key] = report
                except _RateLimited:
                    break
                except (OSError, HTTPException, ValueError, TypeError, LookupError, RecursionError, OverflowError):
                    continue
        finally:
            _gate.release()

    if not plan or expired() or not _gate.acquire(blocking=False):
        return missing
    # A rolling 9,500 requests/day also stays below 300,000 in a 31-day month.
    while _calls and _calls[0] <= start - 86400:
        _calls.popleft()
    cost = len(cities) + len(forecasts)
    if start < _until or len(_calls) + cost > 9500:
        _gate.release()
        return missing
    _calls.extend([start] * cost)
    _until = start + max(2, cost)
    try:
        worker = Thread(target=run, daemon=True)
        worker.start()
    except RuntimeError:
        _gate.release()
        return missing
    # A blocked worker keeps the gate until it exits. Snapshot completed items only.
    while worker.is_alive() and not expired():
        worker.join(timeout=0.05)
    done = results.copy()
    return missing if stopped() else [done.get(item) for item in plan]


def lookup(query: str, stopped, *, time_only: bool) -> str:
    tool = "local_time" if time_only else "weather"
    result, = batch([(tool, query)], stopped)
    if result is None:
        raise ValueError(_ERROR)
    return result
