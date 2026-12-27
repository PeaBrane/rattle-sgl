"""Two Qwen replicas and two independent, deliberately skewed routing indexes."""

import asyncio
from contextlib import AsyncExitStack
import json
from pathlib import Path
import sys

from transformers import AutoTokenizer

from protocols.route.index import page_keys
from tests.http_smoke import COMPLETIONS, get_json, post
from tests.routing import reserve_ports, server, sync
from tests.worker_modes import drained, ready


async def run(model, scheduler, controller, index):
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompt = tokenizer.encode(" Monday Tuesday Wednesday Thursday Friday Saturday Sunday" * 6,
                              add_special_tokens=False)
    keys = page_keys(prompt[:-1], 16)
    assert len(keys) == 2 and len(prompt) + 3 < 48, prompt
    sticky = keys[0] % 2
    owner = 1 - sticky
    payload = {"prompt": prompt, "max_tokens": 4}
    x, y, p, q = await reserve_ports()
    worker = ["--epoch", 1, "--binary", scheduler, "--hicache-controller", controller,
              "--cpu-pages", 8, "--num-pages", 96, "--batch-size", 1,
              "--allow-gpu-cache-drop", "--ignore-eos"]
    frontend = ["--index", index, "--workers", x, y, "--poll-ms", 0]
    results = []
    async with AsyncExitStack() as stack:
        async def start(role, port, args):
            return await stack.enter_async_context(server(
                role, port, "--model", model, *args, width=16, timeout=420, ready=ready,
            ))

        workers = [await start("worker", port, worker) for port in (x, y)]
        warm, cold = workers[owner], workers[sticky]
        expected = (await post(warm, **payload))["choices"]
        assert expected[0]["text"].strip() and expected[0]["finish_reason"] == "length"
        assert (await post(cold, **payload))["choices"] == expected
        await get_json(cold, "POST", "/flush_cache")
        a, b = [await start("frontend", port, frontend) for port in (p, q)]

        async def check(front, replica, gpu, cpu, reused, restored):
            target = workers[replica]
            before = await drained(target)
            async with front.post(COMPLETIONS, json=payload) as response:
                assert response.status == 200, await response.text()
                h = response.headers
                assert (int(h["X-Replica"]), int(h["X-Hint-GPU-Pages"]),
                        int(h["X-Hint-CPU-Pages"])) == (replica, gpu, cpu), h
                body = await response.json()
                assert body["choices"] == expected and body["usage"]["completion_tokens"] == 4, body
            after = await drained(target)
            hits = after["driver"]["hits"] - before["driver"]["hits"]
            copies = (after["execution"]["stats"]["restores"]
                      - before["execution"]["stats"]["restores"])
            assert (hits, copies) == (reused, restored), (before, after)
            results.append(dict(replica=replica, gpu=gpu, cpu=cpu, hit_tokens=hits, restores=copies))

        await check(a, owner, 2, 0, 32, 0)
        await get_json(warm, "POST", "/internal/drop_gpu")
        hints = await get_json(warm, "GET", "/routing?full")
        assert hints["gpu"] == [] and hints["cpu"] == sorted(keys), hints
        assert (await sync(a))[owner]["events"] == 1
        await check(a, owner, 0, 2, 0, 2)
        # B still advertises GPU hits. Force both tiers cold behind its back.
        await get_json(warm, "POST", "/flush_cache")
        await check(b, owner, 2, 0, 0, 0)
        await get_json(warm, "POST", "/flush_cache")
        await sync(b, full=True)
        await check(b, sticky, 0, 0, 0, 0)
        for session in workers:
            await drained(session)
    evidence = dict(sticky=sticky, prompt_tokens=len(prompt), choices=expected, routes=results)
    Path("results/tier_routing.json").write_text(json.dumps(evidence, indent=2))
    print(evidence)


if __name__ == "__main__":
    asyncio.run(run(*sys.argv[1:]))
