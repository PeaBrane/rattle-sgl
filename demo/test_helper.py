"""Exercise the private helper over local sockets. External providers stay mocked."""
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest import TestCase
from unittest.mock import patch

from demo.space import helper, lookup, rates, weather


def request(tool="calculate", query="4 * 7", **extra):
    return dict(tool=tool, latest="Compute this.", calls=[dict(tool=tool, query=query)], **extra)


def wire(body):
    return json.dumps(body, ensure_ascii=False).encode() + b"\n"


def local_reply(body):
    client, peer = socket.socketpair()
    control, parent = socket.socketpair()
    with client, peer, control, parent:
        client.settimeout(2)
        client.sendall(body if isinstance(body, bytes) else wire(body))
        helper._respond(peer, control)
        return json.loads(client.recv(65536))


class ToolProcess(TestCase):
    def test_private_process_and_document_isolation(self):
        with TemporaryDirectory() as directory:
            endpoint = Path(directory, "tools.sock")

            def submit(body):
                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(3)
                    client.connect(str(endpoint))
                    client.sendall(wire(body))
                    with client.makefile("rb") as stream:
                        reply = json.loads(stream.readline())
                        self.assertEqual(stream.read(), b"")
                        return reply

            with helper.serve(endpoint) as child:
                self.assertNotEqual(child.pid, os.getpid())
                doc = "signal " + "é" * ((helper.MAX_DOCUMENT - 8) // 2) + "."
                item = request("search_document", "signal", document=doc)
                source, = submit(item)["results"]
                self.assertEqual(source[0], "Document")
                self.assertTrue(source[1][0]["snippet"].startswith("signal "))
                self.assertLessEqual(len(source[1][0]["snippet"]), 400)
                for other in ("no matching words", doc + "x", "signal\0", ""):
                    with self.subTest(size=len(other)):
                        self.assertEqual(set(submit(dict(item, document=other))), {"error"})
                batch = dict(tool="auto", latest="Calculate both", calls=[
                    dict(tool="calculate", query="2+3"), dict(tool="calculate", query="9*7")
                ])
                self.assertEqual([r[1][0]["snippet"] for r in submit(batch)["results"]], ["5", "63"])
                self.assertEqual(submit(request())["results"][0][1][0]["snippet"], "28")
                self.assertIsNone(child.poll())
            self.assertFalse(endpoint.exists())
            self.assertEqual(child.returncode, 0)

    def test_refuses_shared_socket_directory(self):
        with TemporaryDirectory() as directory:
            endpoint = Path(directory, "tools.sock")
            endpoint.parent.chmod(0o750)
            with self.assertRaises(ValueError), helper.serve(endpoint):
                self.fail("Shared tool endpoint")
            self.assertFalse(endpoint.exists())


class ToolBoundary(TestCase):
    def test_validate_whole_batch_before_side_effects(self):
        web = request("web_search", "public query")
        auto = dict(web, tool="auto")
        first, = web["calls"]
        unsupported = dict(tool="shell", query="noop")
        invalid = [
            dict(auto, latest="Please do not use any tools."),
            dict(web, latest="My API key is secret."),
            request("web_search", "https://private.invalid"),
            request("weather", "user@example.org"),
            dict(web, document="private"),
            dict(web, history=["private"]),
            dict(web, calls=[dict(first, path="private")]),
            dict(web, tool="calculate"),
            dict(auto, calls=[first, unsupported]),
            dict(auto, calls=[first, dict(tool="calculate", query="1/0")]),
            dict(auto, calls=[first, dict(tool="read_result", query="next")]),
            dict(auto, calls=[first, dict(tool="search_document", query="file")]),
            dict(auto, calls=[first] * 5),
            dict(auto, calls=[first, dict(tool="weather", query="A"), dict(tool="weather", query="a")]),
            request("search_document", "foo", filename="private"),
            request("search_document", "＜tag＞", document="foo"),
            wire(web).replace(b'"latest":', b'"latest":"earlier","latest":'),
            b'{"tool":"\\ud800"}\n',
            b"\xff\n",
        ]
        with (patch.object(helper.toolplan, "dispatch") as batch,
              patch.object(helper.webtool, "execute") as single):
            for index, bad in enumerate(invalid):
                with self.subTest(index=index):
                    self.assertEqual(set(local_reply(bad)), {"error"})
            batch.assert_not_called()
            single.assert_not_called()

    def test_ordered_results_partial_failure_and_shared_cooldown(self):
        batch = dict(latest="Calculate and look up these items", tool="auto", calls=[
            dict(tool="weather", query="Berlin"),
            dict(tool="read_result", query="example"),
            dict(tool="calculate", query="2 * 8"),
            dict(tool="currency", query="10 USD to EUR"),
        ])
        page = [{"title": "Example", "url": "https://example.org/", "snippet": "excerpt"}]
        links = [{"title": "Rates", "url": "https://example.org/rates"}]
        with (patch.object(lookup, "_until", {}), patch.object(lookup, "monotonic", return_value=10),
              patch.object(lookup, "_attempt", return_value=page) as search,
              patch.object(weather, "batch", return_value=[None]),
              patch.object(rates, "batch", return_value=[("Converted", links)])):
            rows = local_reply(batch)["results"]
            self.assertIsNone(rows[0])
            self.assertEqual(rows[1], ["Tavily", page, []])
            self.assertEqual(rows[2][1][0]["snippet"], "16")
            self.assertEqual(rows[3][2], links)
            self.assertEqual(set(local_reply(request("web_search", "other"))), {"error"})
            search.assert_called_once()
            self.assertEqual(search.call_args.args[1], "example")
            self.assertTrue(search.call_args.args[-1])

    def test_disconnect_cancels_and_suppresses_late_result(self):
        started, release, cancelled = Event(), Event(), Event()

        def search(query, stopped, **kwargs):
            started.set()
            release.wait(2)
            if stopped():
                cancelled.set()
            return "Tavily", [{"title": "late", "snippet": "must not escape"}]

        client, peer = socket.socketpair()
        control, parent = socket.socketpair()
        with client, peer, control, parent, patch.object(lookup, "search", side_effect=search):
            client.sendall(wire(request("web_search", "example")))
            thread = Thread(target=helper._respond, args=(peer, control))
            thread.start()
            self.assertTrue(started.wait(2))
            client.shutdown(socket.SHUT_WR)
            release.set()
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertTrue(cancelled.is_set())
            peer.close()
            self.assertEqual(client.recv(1024), b"")
        self.assertEqual(local_reply(request())["results"][0][0], "Calculator")

    def test_provider_error_redaction(self):
        with patch.object(lookup, "search", side_effect=RuntimeError("private provider body")):
            reply = local_reply(request("read_result", "other"))
        self.assertEqual(set(reply), {"error"})
        self.assertNotIn("private", reply["error"])
