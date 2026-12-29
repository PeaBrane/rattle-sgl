"""Offline checks for the public Space's city lookup boundary."""
from collections import deque
from datetime import UTC, datetime
from threading import Event, Thread
from time import monotonic
from unittest import TestCase
from unittest.mock import call, patch
from urllib.parse import parse_qs, urlsplit

from demo.space import weather
from demo.test_lookup import Reply


class Clock(datetime):
    @classmethod
    def now(cls, tz):
        return datetime(2026, 10, 25, 1, 30, tzinfo=UTC).astimezone(tz)


def city(**overrides):
    place = dict(name="Berlin", country="Germany", timezone="Europe/Berlin",
                 latitude=52.52, longitude=13.41)
    return Reply({"results": [{**place, **overrides}]})


def forecast(**overrides):
    return Reply({
        "current": {"time": "2026-10-25T02:15", "temperature_2m": 6.4, "weather_code": 61},
        "daily": {"time": ["2026-10-25", "2026-10-26"], "temperature_2m_min": [2, -1],
                  "temperature_2m_max": [13, 10], "weather_code": [61, 0], **overrides},
    })


class Weather(TestCase):
    def setUp(self):
        self.connect = self.enterContext(patch.object(weather, "HTTPSConnection"))
        self.client = self.connect.return_value
        self.enterContext(patch.object(weather, "_until", 0))
        self.enterContext(patch.object(weather, "_calls", deque()))
        self.enterContext(patch.object(weather, "datetime", Clock))
        self.stop = Event()

    def lookup(self, query="Berlin, Germany", *, time_only=False):
        return weather.lookup(query, self.stop.is_set, time_only=time_only)

    def unavailable(self, *args, **kwargs):
        with self.assertRaises(ValueError) as failure:
            self.lookup(*args, **kwargs)
        self.assertEqual(str(failure.exception), "City lookup unavailable. Try a city and country again later.")
        self.assertIsNone(failure.exception.__context__)

    def test_fixed_hosts_no_forwarded_headers_and_local_forecast(self):
        self.client.getresponse.side_effect = [city(), forecast()]
        report = self.lookup()
        self.assertIn("Berlin, Germany · 2026-10-25 02:30 (Europe/Berlin, UTC+0100)", report)
        self.assertIn("CURRENT (model estimate at 02:15) 6.4 °C, light rain", report)
        self.assertIn("2026-10-26 forecast, clear, low -1 °C, high 10 °C", report)
        self.assertLessEqual(len(report), 600)
        self.assertEqual(self.connect.call_args_list, [
            call("geocoding-api.open-meteo.com", timeout=2.25),
            call("api.open-meteo.com", timeout=2.25),
        ])
        first, second = self.client.request.call_args_list
        for request, path in ((first, "/v1/search"), (second, "/v1/forecast")):
            self.assertEqual(request.args, ("GET", request.args[1]))
            self.assertEqual(request.kwargs, {})
            self.assertEqual(urlsplit(request.args[1]).path, path)
        self.assertEqual(parse_qs(urlsplit(first.args[1]).query), {"name": ["Berlin, Germany"], "count": ["1"]})
        self.assertEqual(parse_qs(urlsplit(second.args[1]).query), {
            "latitude": ["52.52"], "longitude": ["13.41"], "timezone": ["Europe/Berlin"],
            "forecast_days": ["2"], "temperature_unit": ["celsius"],
            "current": ["temperature_2m,weather_code"],
            "daily": ["temperature_2m_min,temperature_2m_max,weather_code"],
        })

    def test_time_only_uses_iana_zone_and_country_filter_without_weather(self):
        self.client.getresponse.return_value = city(name="Kathmandu", country="Nepal", timezone="Asia/Kathmandu")
        result = self.lookup("काठमाडौं, np", time_only=True)
        self.assertEqual(result, "Kathmandu, Nepal · 2026-10-25 07:15 AM (Asia/Kathmandu, UTC+0545).")
        self.client.request.assert_called_once()
        self.assertEqual(parse_qs(urlsplit(self.client.request.call_args.args[1]).query),
                         {"name": ["काठमाडौं"], "count": ["1"], "countryCode": ["NP"]})

    def test_local_clock_distinguishes_noon_and_midnight(self):
        for hour, marker in ((0, "AM"), (12, "PM")):
            weather._until = 0
            self.client.getresponse.return_value = city(name="London", country="UK", timezone="Europe/London")
            with patch.object(Clock, "now", return_value=datetime(2026, 12, 29, hour, 1, tzinfo=UTC)):
                report = self.lookup("London", time_only=True)
                self.assertIn(f"12:01 {marker}", report)

    def test_batch_shares_city_and_forecast_and_restores_request_order(self):
        self.client.getresponse.side_effect = [
            city(), forecast(), city(name="New York", country="United States", timezone="America/New_York"),
        ]
        calls = [("weather", "Berlin, DE"), ("local_time", "New York"),
                 ("local_time", " berlin , de "), ("weather", "BERLIN,DE")]
        report, new_york, berlin, duplicate = weather.batch(calls, self.stop.is_set)
        self.assertIn("CURRENT (model estimate at 02:15) 6.4 °C", report)
        self.assertIn("New York, United States · 2026-10-24 09:30 PM", new_york)
        self.assertIn("Berlin, Germany · 2026-10-25 02:30 AM", berlin)
        self.assertNotIn("CURRENT", berlin)
        self.assertEqual(report, duplicate)
        self.assertEqual(self.client.request.call_count, 3)
        self.assertEqual(len(weather._calls), 3)

    def test_missing_city_and_failed_forecast_leave_other_items_available(self):
        self.client.getresponse.side_effect = [Reply({"results": []}), city(), Reply(status=503)]
        calls = [("local_time", "Unknown"), ("weather", "Berlin"),
                 ("weather", "Unknown"), ("local_time", "Berlin")]
        results = weather.batch(calls, self.stop.is_set)
        self.assertEqual(results[:3], [None, None, None])
        self.assertIn("Berlin, Germany", results[3])
        self.assertEqual(self.client.request.call_count, 3)

    def test_validate_whole_plan_before_quota_or_network(self):
        weather.validate("São Paulo, Brazil")
        with self.assertRaisesRegex(ValueError, "^City lookup unavailable"):
            weather.validate("secret.example")
        valid = ("local_time", "Berlin")
        for plan in ([valid, ("weather", "secret.example")], [valid, ("lookup", "Berlin")],
                     [valid, ("weather",)], [valid] * 5):
            with self.subTest(plan=plan), self.assertRaises(ValueError) as failure:
                weather.batch(plan, self.stop.is_set)
            self.assertNotIn("secret", str(failure.exception))
        self.assertEqual(weather.batch([], self.stop.is_set), [])
        self.assertFalse(weather._calls)
        self.assertEqual(weather._until, 0)
        self.connect.assert_not_called()

    def test_batch_cancellation_discards_completed_items_and_skips_later_cities(self):
        def send():
            if self.client.request.call_count == 2:
                self.stop.set()
            return city()

        self.client.getresponse.side_effect = send
        calls = [("local_time", "Berlin"), ("weather", "London"), ("local_time", "Paris")]
        self.assertEqual(weather.batch(calls, self.stop.is_set), [None] * 3)
        self.assertEqual(self.client.request.call_count, 2)

    def test_single_deadline_keeps_prior_result_and_prevents_another_city(self):
        calls = [("local_time", "Berlin"), ("weather", "London"), ("local_time", "Paris")]
        with patch.object(weather, "monotonic", return_value=10) as now:
            def send():
                now.return_value += 3
                return city()

            self.client.getresponse.side_effect = send
            results = weather.batch(calls, self.stop.is_set)
        self.assertIn("Berlin, Germany", results[0])
        self.assertEqual(results[1:], [None, None])
        self.assertEqual(self.client.request.call_count, 2)

    def test_provider_backoff_halts_batch_and_applies_to_next_lookup(self):
        self.client.getresponse.side_effect = [city(), Reply(status=429, **{"Retry-After": "120"})]
        with patch.object(weather, "monotonic", return_value=10) as now:
            results = weather.batch([("weather", "Berlin"), ("local_time", "Paris")], self.stop.is_set)
            self.assertEqual(results, [None, None])
            now.return_value = 100
            self.unavailable(time_only=True)
        self.assertEqual(self.client.request.call_count, 2)

    def test_bad_queries_and_early_stop_never_connect(self):
        for query in (None, "", " ", ",", "a", "a" * 97, "Paris, ", "Paris, France, CA", "123 Main St",
                      "https://host.test", "host.test", "user@host", "a?b", "a#b", "a&b", "a%26b",
                      "<query>", "a\r\nb", "a\ud800", "a\u202eb", "a／b"):
            with self.subTest(query=query):
                self.unavailable(query)
        self.stop.set()
        self.unavailable()
        self.connect.assert_not_called()

    def test_bounded_json_no_redirect_and_no_arbitrary_time_zone_or_coordinates(self):
        redirect = Reply(status=302, Location="https://evil.test")
        giant = Reply(b"x" * 100000)
        for reply in (giant, redirect, Reply(b"private"), Reply({"results": []}),
                      city(timezone="../../etc/passwd"), city(timezone="Fake/Place"),
                      city(name="<tool_call>"), city(latitude=True), city(longitude=float("nan")),
                      city(longitude=181), TimeoutError("private")):
            weather._until = 0
            self.client.getresponse.side_effect = [reply]
            self.unavailable()
            self.client.request.assert_called_once()
            self.client.request.reset_mock()
        self.assertEqual(giant.consumed, 16385)
        self.assertEqual(redirect.consumed, 0)

    def test_reject_stale_or_malformed_forecasts(self):
        for reply in (forecast(time=["2026-01-01", "2026-01-02"]), forecast(weather_code=[2, False]),
                      forecast(temperature_2m_max=[-4, 1]), forecast(temperature_2m_min=[None, 4]),
                      Reply(status=429), Reply({"error": True, "reason": "private"})):
            weather._until = 0
            self.client.getresponse.side_effect = [city(), reply]
            self.unavailable()

    def test_shared_cooldown_and_retry_after(self):
        self.client.getresponse.side_effect = [city(), Reply(status=429, **{"Retry-After": "120"}), city()]
        with patch.object(weather, "monotonic", return_value=10) as now:
            self.lookup(time_only=True)
            self.unavailable()
            now.return_value = 13
            self.unavailable()
            now.return_value = 100
            self.unavailable(time_only=True)
            now.return_value = 134
            self.lookup(time_only=True)
        self.assertEqual(self.client.request.call_count, 3)

    def test_reserve_both_calls_before_sending_and_recover_after_window(self):
        weather._calls.extend([1] * 9499)
        self.client.getresponse.side_effect = [city(), city(), forecast()]
        with patch.object(weather, "monotonic", return_value=10) as now:
            self.unavailable()
            self.client.request.assert_not_called()
            self.lookup(time_only=True)
            now.return_value = 20
            self.unavailable(time_only=True)
            now.return_value = 86402
            self.lookup()
        self.assertEqual(self.client.request.call_count, 3)

    def test_cancel_during_connect_or_before_forecast(self):
        self.client.connect.side_effect = self.stop.set
        self.unavailable()
        self.client.request.assert_not_called()
        weather._until = 0
        self.stop = Event()
        self.client.connect.side_effect = None

        def cancel():
            self.stop.set()
            return city()

        self.client.getresponse.side_effect = cancel
        self.unavailable()
        self.client.request.assert_called_once()

    def test_blocked_dns_cannot_hold_the_caller_or_spawn_a_second_worker(self):
        entered, release = Event(), Event()
        workers = []

        def record(**kwargs):
            workers.append(Thread(**kwargs))
            return workers[-1]

        def block():
            entered.set()
            release.wait(2)

        self.client.connect.side_effect = block
        with patch.object(weather, "_BUDGET", 0.15), patch.object(weather, "Thread", record):
            start = monotonic()
            try:
                self.unavailable()
                self.assertTrue(entered.is_set())
                self.assertLess(monotonic() - start, 1)
                weather._until = 0
                self.unavailable(time_only=True)
                self.assertEqual(len(workers), 1)
            finally:
                release.set()
                for worker in workers:
                    worker.join(timeout=1)
        self.client.request.assert_not_called()
        self.client.close.assert_called_once()
