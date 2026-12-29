"""Offline checks of Tokyo distance pricing and the shared ECB lookup."""
from datetime import UTC, datetime
from threading import Event, Thread
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

from demo.space import rates
from demo.test_lookup import Reply


def xml(day="2026-05-08", rows='<Cube currency="USD" rate="1.2"/><Cube currency="JPY" rate="180"/>'):
    return f"""<?xml version="1.0" encoding="UTF-8"?>
        <gesmes:Envelope xmlns:gesmes="http://www.gesmes.org/xml/2002-08-01"
                         xmlns="http://www.ecb.int/vocabulary/2002-08-01/eurofxref">
          <gesmes:subject>Reference rates</gesmes:subject>
          <Cube><Cube time="{day}">{rows}</Cube></Cube>
        </gesmes:Envelope>""".encode()


def reply(raw=None, mime="text/xml", **kwargs):
    result = Reply(xml() if raw is None else raw, **kwargs)
    result.headers.replace_header("Content-Type", mime)
    return result


class Rates(TestCase):
    def setUp(self):
        self.connect = self.enterContext(patch.object(rates, "HTTPSConnection"))
        self.client = self.connect.return_value
        self.client.getresponse.side_effect = [reply()]
        self.enterContext(patch.object(rates, "_until", 0))
        self.enterContext(patch.object(rates, "_cached", None))
        self.clock = self.enterContext(patch.object(rates, "datetime"))
        self.clock.now.return_value = datetime(2026, 5, 11, tzinfo=UTC)
        self.stop = Event()

    def batch(self, *calls):
        return rates.batch(list(calls), self.stop.is_set)

    def test_shared_cross_rates_dated_sources_and_fixed_request(self):
        fare, cross, euro, inverse = self.batch(
            ("taxi", "Tokyo, Japan 10 km to USD"), ("currency", "4,400 JPY to USD"),
            ("currency", "5.50 eur in JPY"), ("currency", "12 USD to EUR"))
        self.connect.assert_called_once_with("www.ecb.europa.eu", timeout=2.25)
        self.client.request.assert_called_once_with("GET", "/stats/eurofxref/eurofxref-daily.xml")
        self.client.close.assert_called_once()
        for text, links in (fare, cross):
            self.assertIn("4,400 JPY ≈ 29.33 USD (ECB reference, 2026-05-08)", text)
            self.assertEqual(set(links[-1]), {"title", "url"})
            self.assertTrue(links[-1]["url"].startswith("https://www.ecb.europa.eu/"))
        self.assertIn("990.00 JPY", euro[0])
        self.assertIn("10.00 EUR", inverse[0])
        self.assertEqual(len(cross[1]), 1)
        self.assertEqual(len(fare[1]), 2)
        self.assertIn("taxi-tokyo.or.jp", fare[1][0]["url"])
        for label in ("23 wards", "daytime", "estimate", "traffic", "surcharges", "fees"):
            self.assertIn(label, fare[0])

    def test_metres_and_upper_limit_without_network(self):
        for km, expected in (("0.001", "500"), ("1", "500"), ("1.001", "600"), ("1.232", "600"),
                             ("1.233", "700"), ("7", "3,100"), ("9.7", "4,300"), ("20", "8,700")):
            with self.subTest(km=km):
                text, links = self.batch(("taxi", f"Tokyo {km}km"))[0]
                self.assertIn(f"· {expected} JPY.", text)
                self.assertEqual(len(links), 1)
        self.connect.assert_not_called()

    def test_invalid_batches_rejected_before_any_network_io(self):
        valid = ("currency", "100 JPY to USD")
        rates.validate(*valid)
        rates.validate("taxi", "Tokyo, Japan, 5 km in usd")
        self.assertEqual(self.batch(), [])
        for call in (None, ("unknown", "query"), ("currency",), ("currency", None),
                     ("taxi", "Osaka 5 km"), ("taxi", "Tokyo -1 km"), ("taxi", "Tokyo 20.001 km"),
                     ("taxi", "Tokyo 0 km"), ("taxi", "Tokyo 10 mi"), ("taxi", "Tokyo 1.0001km"),
                     ("taxi", "Tokyo 2 km BTC"), ("taxi", "Tokyo 5 km USD\n"), ("taxi", "Tokyo ١ km"),
                     ("currency", "1 USD to USD"), ("currency", "1 USD to XYZ"),
                     ("currency", "5,00 JPY to USD"), ("currency", "NaN USD to EUR"),
                     ("currency", "1e10 USD to EUR"), ("currency", "0 USD to EUR"),
                     ("currency", "1 USD to EUR https://example.com"),
                     ("currency", "1" * 90 + " USD to EUR")):
            with self.subTest(call=call), self.assertRaises(ValueError):
                self.batch(valid, call)
        with self.assertRaises(ValueError):
            self.batch(*[valid] * 5)
        with self.assertRaises(ValueError):
            rates.validate("taxi", "Tokyo 10 km # credentials")
        self.connect.assert_not_called()

    def test_missing_quote_only_invalidates_dependent_conversions(self):
        missing, fare, tiny = self.batch(("currency", "5 GBP to USD"), ("taxi", "Tokyo 10 km GBP"),
                                         ("currency", "0.5 JPY to USD"))
        self.assertIsNone(missing)
        self.assertIn("4,400 JPY (GBP conversion unavailable)", fare[0])
        self.assertEqual(len(fare[1]), 1)
        self.assertIn("under 0.01 USD", tiny[0])

    def test_bad_feed_has_yen_only_fallback_and_no_untrusted_text(self):
        large = reply(b"x" * 100000)
        redirect = reply(status=302, Location="https://evil.test")
        for response in (large, redirect, TimeoutError("private"), reply(mime="text/html"),
                         reply(xml("2026-05-05")), reply(xml("2026-05-12")), reply(xml("2026-02-30")),
                         reply(xml(rows='<Cube currency="USD" rate="0"/>')),
                         reply(xml(rows='<Cube currency="USD" rate="NaN"/>')),
                         reply(xml(rows='<Cube currency="USD" rate="1e999"/>')),
                         reply(xml(rows='<Cube currency="EUR" rate="7"/>')),
                         reply(xml(rows='<Cube currency="USD" rate="2"/>' * 2)),
                         reply(xml().replace(b"</Cube>", b'</Cube><Cube time="2026-05-08"/>', 1)),
                         reply(b'<!DOCTYPE foo [<!ENTITY x "private">]>' + xml().split(b"?>", 1)[1]),
                         reply(xml()[:-20]), reply(b"\xff")):
            with self.subTest(response=response):
                rates._until = 0
                self.client.getresponse.side_effect = [response]
                missing, fare = self.batch(("currency", "1 EUR to USD"), ("taxi", "Tokyo 10 km USD"))
                self.assertIsNone(missing)
                self.assertIn("4,400 JPY (USD conversion unavailable)", fare[0])
                self.assertNotIn("private", repr(fare))
                self.assertEqual(len(fare[1]), 1)
                self.client.request.assert_called_once()
                self.client.request.reset_mock()
        self.assertEqual(redirect.consumed, 0)
        self.assertEqual(large.consumed, 16385)

    def test_cache_freshness_and_backoff(self):
        self.client.getresponse.side_effect = [
            reply(), reply(status=429, **{"Retry-After": "120"}), reply(xml("2026-05-14"))]
        call = ("currency", "1 EUR to JPY")
        with patch.object(rates, "monotonic", return_value=1) as now:
            initial = self.batch(call)
            self.assertIn("2026-05-08", initial[0][0])
            now.return_value = 800
            self.assertEqual(self.batch(call), initial)
            self.clock.now.return_value = datetime(2026, 5, 14, tzinfo=UTC)
            self.assertEqual(self.batch(call), [None])
            self.client.request.assert_called_once()
            now.return_value = 902
            self.assertEqual(self.batch(call), [None])
            now.return_value = 1010
            self.assertEqual(self.batch(call), [None])
            now.return_value = 1023
            self.assertIn("2026-05-14", self.batch(call)[0][0])
        self.assertEqual(self.client.request.call_count, 3)

    def test_cancel_suppresses_even_local_taxi_results(self):
        calls = [("taxi", "Tokyo 1 km"), ("currency", "1 EUR to USD")]
        self.stop.set()
        self.assertEqual(self.batch(*calls), [None, None])
        self.connect.assert_not_called()
        self.stop.clear()
        self.client.connect.side_effect = self.stop.set
        self.assertEqual(self.batch(*calls), [None, None])
        self.client.request.assert_not_called()

    def test_timed_out_worker_holds_slot_and_cannot_issue_late_request(self):
        entered, release = Event(), Event()
        workers = []

        def record(**kwargs):
            workers.append(Thread(**kwargs))
            return workers[-1]

        def block():
            entered.set()
            release.wait(2)

        self.client.connect.side_effect = block
        with patch.object(rates, "_BUDGET", 0.15), patch.object(rates, "Thread", record):
            start = monotonic()
            try:
                self.assertEqual(self.batch(("currency", "1 EUR to USD")), [None])
                self.assertTrue(entered.is_set())
                self.assertLess(monotonic() - start, 1)
                rates._until = 0
                self.assertIn("conversion unavailable", self.batch(("taxi", "Tokyo 10 km USD"))[0][0])
                self.assertEqual(len(workers), 1)
            finally:
                release.set()
                for worker in workers:
                    worker.join(timeout=1)
        self.client.request.assert_not_called()
        self.client.close.assert_called_once()
