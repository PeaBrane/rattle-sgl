"""Check the token server's registration contract without loading a model."""

import json
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase

from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from serving.http_server import MockTokenizer, SERVICE
from serving.token_api import install


class Registration(IsolatedAsyncioTestCase):
    async def test_forward_budget_depends_on_execution_mode(self):
        for mode, batch_size, chunk_size, context, expected in (
            ("batch", 8, 128, 4096, 1024),
            ("batch", 8, 128, 64, 512),
            ("batch", 8, 1024, 4096, 4096),
            ("pd", 1, 128, 4096, 128),
            ("pd", 1, 128, 64, 64),
            ("hicache", 1, 128, 4096, 16),
            ("spec", 1, 128, 1536, 1536),
        ):
            with self.subTest(mode=mode, chunk_size=chunk_size, context=context):
                app = web.Application()
                app[SERVICE] = SimpleNamespace(
                    failed=False, stopping=False, model="fixture", context_limit=context,
                    ignore_eos=True, tokenizer=MockTokenizer(),
                )
                install(app, SimpleNamespace(
                    execution=mode, batch_size=batch_size, chunk_size=chunk_size,
                    page_size=16, num_pages=256,
                ))
                request = make_mocked_request("GET", "/internal/info", app=app)
                route = await app.router.resolve(request)
                response = await route.handler(request)
                self.assertEqual(response.status, 200)
                info = json.loads(response.body)
                self.assertEqual(info["max_num_batched_tokens"], expected)
                self.assertEqual(info["batch_size"], batch_size)
                self.assertEqual(info["context_length"], context)
                self.assertEqual(info["num_pages"], 256)
