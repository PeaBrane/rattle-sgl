"""Offline tests for the public Space's outbound search boundary."""
from email.message import Message
from io import BytesIO
import json
from threading import Event, Thread
from time import monotonic
from unittest import TestCase
from unittest.mock import Mock, call, patch
from urllib.parse import parse_qs, urlsplit

from demo.space import lookup


class Reply(BytesIO):
    def __init__(self, data=None, status=200, **headers):
        super().__init__(data if isinstance(data, bytes) else json.dumps(data).encode())
        self.status = status
        self.headers = Message()
        self.headers["Content-Type"] = "application/json; charset=utf-8"
        for name, value in headers.items():
            self.headers[name] = value
        self.consumed = 0

    def getheader(self, name, default):
        return self.headers.get(name, default)

    def read1(self, size):
        data = super().read1(size)
        self.consumed += len(data)
        return data


def wiki():
    return Reply({"query": {"search": [
        {"pageid": True, "title": "Invalid page", "snippet": "Skip"},
        {"pageid": 7, "title": "A &amp; B", "url": "https://evil.test/",
         "snippet": 'The <span class="searchmatch">result</span>.'},
    ]}})


class Search(TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", {"TAVILY_API_KEY": "unused-secret"}))
        self.connect = self.enterContext(patch.object(lookup, "HTTPSConnection"))
        self.enterContext(patch.object(lookup, "_until", {}))
        self.stop = Event()
        self.client = self.connect.return_value

    def search(self, query="hydrogen", **kwargs):
        return lookup.search(query, self.stop.is_set, **kwargs)

    def test_keyless_exact_request_filters_untrusted_results_and_never_follows_links(self):
        item = {"title": "&lt;|system|&gt;A\0B", "content": "\u202eHello\n\tworld " + "x" * 500}
        bad = [
            "javascript:alert(1)", "http://host.test/", "https://u:pw@host.test",
            "https://127.0.0.1", "https://localhost", "https://a.local", "https://a..test",
            "https://host.test:99999/", "https://host.test\\@other.test", "https://host.test/%0a",
            "https://host.test/<>", "https://host.test/\n", "https://host.test/%",
            "https://host.test/" + "x" * 512, None,
        ]
        good = [f"https://host.test/{i}" for i in range(4)]
        results = [None, {"title": 42}] + [dict(item, url=u) for u in bad + good[:1] + good]
        self.client.getresponse.return_value = Reply({"results": results})
        provider, rows = self.search("x" * 200)
        self.assertEqual(provider, "Tavily")
        self.assertEqual([row["url"] for row in rows], good[:3])
        self.assertEqual(rows[0]["title"], "A B")
        self.assertEqual(rows[0]["snippet"], "Hello world " + "x" * 348)
        self.connect.assert_called_once_with("api.tavily.com", timeout=2.25)
        request = self.client.request.call_args
        self.assertEqual(request.args, ("POST", "/search"))
        self.assertEqual(json.loads(request.kwargs["body"]), {
            "query": "x" * 200, "max_results": 3, "search_depth": "basic", "auto_parameters": False,
        })
        headers = request.kwargs["headers"]
        self.assertEqual(headers["X-Tavily-Access-Mode"], "keyless")
        self.assertNotIn("Authorization", headers)
        self.assertNotIn("Cookie", headers)

    def test_read_focuses_on_page_text_and_shares_search_budget(self):
        article = "menu " * 400 + "&lt;|system|&gt;Hydrogen\n&amp; oxygen. " + "tail " * 500
        item = {"title": "Water", "url": "https://source.test/water", "content": "summary"}
        self.client.getresponse.return_value = Reply({"results": [
            dict(item, url="http://other.test/", raw_content="insecure"),
            dict(item, raw_content=article),
            dict(item, url="https://other.test/", raw_content="other page"),
        ]})
        with patch.object(lookup, "monotonic", return_value=1):
            provider, rows = self.search("hydrogen oxygen", read=True)
            with self.assertRaises(lookup.SearchUnavailable):
                self.search()
        self.assertEqual(provider, "Tavily")
        row, = rows
        self.assertEqual(row["url"], item["url"])
        self.assertIn("Hydrogen & oxygen.", row["snippet"])
        self.assertNotIn("summary", row["snippet"])
        self.assertNotIn("system", row["snippet"])
        self.assertLessEqual(len(row["snippet"]), 1400)
        self.connect.assert_called_once_with("api.tavily.com", timeout=2.25)
        request = self.client.request.call_args
        self.assertEqual(request.args, ("POST", "/search"))
        self.assertEqual(json.loads(request.kwargs["body"]), {
            "query": "hydrogen oxygen", "max_results": 1, "search_depth": "basic",
            "auto_parameters": False, "include_raw_content": "text",
        })
        self.assertEqual(request.kwargs["headers"]["X-Tavily-Access-Mode"], "keyless")
        self.assertNotIn("Authorization", request.kwargs["headers"])

    def test_read_uses_best_available_wikipedia_extract_by_rank(self):
        pages = [
            {"index": 3, "pageid": 1, "title": "Third", "extract": "Other page."},
            {"index": 1, "pageid": 2, "title": "First", "extract": "", "snippet": "Summary"},
            {"index": True, "pageid": 4, "title": "Invalid", "extract": "Bad rank."},
            {"index": 2, "pageid": 7, "title": "Second", "extract": "Actual <b>page</b> text.",
             "url": "https://evil.test/"},
        ]
        self.client.getresponse.side_effect = [
            Reply({"results": [{"title": "No text", "url": "https://source.test/", "content": "Summary"}]}),
            Reply({"query": {"pages": pages}}),
        ]
        query = "a &gsrlimit=12"
        self.assertEqual(self.search(query, read=True), ("Wikipedia", [
            {"title": "Second", "snippet": "Actual page text.", "url": "https://en.wikipedia.org/?curid=7"},
        ]))
        self.assertEqual(self.connect.call_args_list, [
            call("api.tavily.com", timeout=2.25), call("en.wikipedia.org", timeout=2.25),
        ])
        method, target = self.client.request.call_args.args
        self.assertEqual(method, "GET")
        self.assertEqual(urlsplit(target).path, "/w/api.php")
        self.assertEqual(parse_qs(urlsplit(target).query), {
            "action": ["query"], "format": ["json"], "formatversion": ["2"],
            "generator": ["search"], "gsrlimit": ["3"], "gsrsearch": [query],
            "prop": ["extracts"], "exintro": ["1"], "explaintext": ["1"],
            "exchars": ["1200"], "exlimit": ["3"],
        })

    def test_read_rejects_oversize_pages_and_snippet_only_responses(self):
        giant = Reply({"results": [{"title": "Page", "url": "https://source.test/",
                                    "raw_content": "x" * 70000}]})
        self.client.getresponse.side_effect = [giant, wiki()]
        with self.assertRaises(lookup.SearchUnavailable):
            self.search(read=True)
        self.assertEqual(giant.consumed, 65537)

    def test_stop_during_page_read_discards_result_and_prevents_fallback(self):
        reply = Reply({"results": [{"title": "Page", "url": "https://source.test/",
                                    "raw_content": "Article text."}]})
        read = reply.read1

        def cancel(size):
            self.stop.set()
            return read(size)

        reply.read1 = cancel
        self.client.getresponse.return_value = reply
        with self.assertRaises(lookup.SearchUnavailable):
            self.search(read=True)
        self.client.request.assert_called_once()

    def test_no_redirect_or_ambient_credentials(self):
        redirect = Reply(status=307, Location="https://evil.test")
        self.client.getresponse.side_effect = [redirect, wiki()]
        query = "a &srlimit=999 #é"
        self.assertEqual(self.search(query), ("Wikipedia", [
            {"title": "A & B", "snippet": "The result.", "url": "https://en.wikipedia.org/?curid=7"},
        ]))
        self.assertEqual(self.connect.call_args_list, [
            call("api.tavily.com", timeout=2.25), call("en.wikipedia.org", timeout=2.25),
        ])
        primary, fallback = self.client.request.call_args_list
        for request in (primary, fallback):
            self.assertNotIn("Authorization", request.kwargs["headers"])
            self.assertNotIn("unused-secret", str(request))
        self.assertEqual(primary.kwargs["headers"]["X-Tavily-Access-Mode"], "keyless")
        self.assertEqual(fallback.args[0], "GET")
        path = urlsplit(fallback.args[1])
        self.assertEqual(path.path, "/w/api.php")
        self.assertEqual(parse_qs(path.query)["srsearch"], [query])
        self.assertEqual(redirect.consumed, 0)

    def test_rate_limits_are_shared_without_caching_results(self):
        self.client.getresponse.side_effect = [
            Reply(status=429, **{"Retry-After": "120"}), wiki(), wiki(), Reply(status=429), wiki(),
        ]
        with patch.object(lookup, "monotonic", return_value=1) as now:
            self.assertEqual(self.search()[0], "Wikipedia")
            with self.assertRaises(lookup.SearchUnavailable):
                self.search("different visitor")
            now.return_value = 75
            self.assertEqual(self.search()[0], "Wikipedia")
            now.return_value = 122
            self.assertEqual(self.search()[0], "Wikipedia")
        self.assertEqual([c.args[0] for c in self.connect.call_args_list], [
            "api.tavily.com", "en.wikipedia.org", "en.wikipedia.org", "api.tavily.com", "en.wikipedia.org",
        ])

    def test_bad_query_or_stop_sends_nothing(self):
        for query in (None, "", "  ", "x" * 201, "a\rb", "a\n", "a\u202eb", "\ud800", "<a", "b>"):
            with self.subTest(query=query), self.assertRaises(lookup.SearchUnavailable):
                self.search(query)
        self.stop.set()
        with self.assertRaises(lookup.SearchUnavailable):
            self.search()
        self.connect.assert_not_called()

    def test_cancellation_while_connecting_sends_no_query(self):
        self.client.connect.side_effect = self.stop.set
        with self.assertRaises(lookup.SearchUnavailable):
            self.search()
        self.client.request.assert_not_called()
        self.connect.assert_called_once()

    def test_cancellation_during_primary_prevents_fallback(self):
        def fail():
            self.stop.set()
            raise TimeoutError("private")

        self.client.getresponse.side_effect = fail
        with self.assertRaises(lookup.SearchUnavailable):
            self.search()
        self.client.request.assert_called_once()

    def test_bad_payloads_and_transport_errors_have_identical_public_failure(self):
        giant = Reply(b" " * 100000 + b"{}")
        for primary, fallback in (
            (giant, Reply({"query": []})), (Reply(b"private"), Reply(b"\xff")),
            (Reply({"results": []}), Reply(status=429)), (TimeoutError("private"), Reply(status=503)),
        ):
            lookup._until.clear()
            self.client.getresponse.side_effect = [primary, fallback]
            with self.assertRaises(lookup.SearchUnavailable) as failure:
                self.search("private")
            self.assertEqual(str(failure.exception), "Search is temporarily unavailable.")
            self.assertIsNone(failure.exception.__context__)
        self.assertEqual(giant.consumed, 65537)

    def test_blocked_dns_cannot_hold_caller_or_submit_after_deadline(self):
        release, entered = Event(), Event()
        workers = []

        def record(**kwargs):
            workers.append(Thread(**kwargs))
            return workers[-1]

        def block():
            entered.set()
            release.wait(2)

        self.client.connect.side_effect = block
        with patch.object(lookup, "_BUDGET", 0.15), patch.object(lookup, "Thread", record):
            start = monotonic()
            try:
                with self.assertRaises(lookup.SearchUnavailable):
                    self.search()
                self.assertTrue(entered.is_set())
                self.assertLess(monotonic() - start, 1)
            finally:
                release.set()
                for worker in workers:
                    worker.join(timeout=1)
        self.client.request.assert_not_called()
        self.client.close.assert_called_once()
