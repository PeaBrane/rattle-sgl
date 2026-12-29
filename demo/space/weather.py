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


def _report(params, time_only, expired):
    place = _get("city", params, expired)["results"][0]
    location = f"{_name(place['name'])}, {_name(place['country'])}"
    key = place["timezone"]
    if len(key) > 64 or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_+-]*(?:/[A-Za-z0-9_+-]+){0,2}", key):
        raise ValueError(_ERROR)
    zone = ZoneInfo(key)
    if not time_only:
        data = _get("weather", {
            "latitude": _number(place["latitude"], 90), "longitude": _number(place["longitude"], 180),
            "timezone": key, "forecast_days": 2, "temperature_unit": "celsius",
            "current": "temperature_2m,weather_code",
            "daily": "temperature_2m_min,temperature_2m_max,weather_code",
        }, expired)
    now = datetime.now(zone)
    if time_only:
        marker = "AM" if now.hour < 12 else "PM"
        return f"{location} · {now:%Y-%m-%d %I:%M} {marker} ({key}, UTC{now:%z})."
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
    return " ".join(parts)


def lookup(query: str, stopped, *, time_only: bool) -> str:
    """Reserve at most two calls. A timed-out worker holds the gate until it exits."""
    global _until
    start = monotonic()
    deadline = start + _BUDGET
    if not isinstance(query, str) or len(query) > 96 or not query.isprintable():
        raise ValueError(_ERROR)
    city, comma, country = normalize("NFKC", query).partition(",")
    params = {"name": _name(city.strip()), "count": 1}
    if comma:
        country = _name(country.strip())
        if re.fullmatch("[A-Za-z]{2}", country):
            params["countryCode"] = country.upper()
        else:
            params["name"] += ", " + country

    def expired():
        return monotonic() >= deadline or stopped()

    result = []

    def run():
        try:
            result.append(_report(params, time_only, expired))
        except (OSError, HTTPException, ValueError, TypeError, LookupError, RecursionError, OverflowError):
            pass
        finally:
            _gate.release()

    if expired() or not _gate.acquire(blocking=False):
        raise ValueError(_ERROR)
    # A rolling 9,500 requests/day also stays below 300,000 in a 31-day month.
    while _calls and _calls[0] <= start - 86400:
        _calls.popleft()
    cost = 1 if time_only else 2
    if start < _until or len(_calls) + cost > 9500:
        _gate.release()
        raise ValueError(_ERROR)
    _calls.extend([start] * cost)
    _until = start + 2
    try:
        worker = Thread(target=run, daemon=True)
        worker.start()
    except RuntimeError:
        _gate.release()
        raise ValueError(_ERROR) from None
    while worker.is_alive() and not expired():
        worker.join(timeout=0.05)
    if expired() or not result or len(result[0]) > 600:
        raise ValueError(_ERROR)
    return result[0]
