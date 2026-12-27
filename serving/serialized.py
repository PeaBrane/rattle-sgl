"""Single-slot adapters. Only the model thread touches the scheduler or CUDA."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from threading import Event as Stop

from aiohttp import web

from .driver import Driver, Event
from .http_server import Completion, SERVICE, Serving, error


def open_worker(stack, args):
    import torch
    from transformers import AutoTokenizer

    from .qwen import Qwen

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eos = set() if args.ignore_eos else {151643, 151645}
    pages, width = args.num_pages, args.page_size
    with torch.cuda.device(0):
        # The speculative path needs one private draft page beyond the advertised pool.
        model = Qwen(args.model, pages + (args.execution == "spec"), width)
        if args.execution == "spec":
            from .spec_backend import Backend
            from .speculative import open_decoder

            decoder = stack.enter_context(open_decoder(model, args.binary, args.controller, min(4, width)))
            driver = decoder.driver
            driver.eos = eos
            backend = Backend(decoder)
        else:
            driver = stack.enter_context(closing(Driver(args.binary, pages, width, 1, args.chunk_size)))
            driver.eos = eos
            if args.execution == "pd":
                from protocols.pd.client import Handoff
                from .disagg import Split

                with torch.cuda.device(1):
                    decode = Qwen(args.model, pages, width)
                control = stack.enter_context(Handoff(args.controller))
                backend = Split(driver, control, model, decode)
            else:
                from protocols.hicache.adapter import HiCache
                from .hicache import TieredQwen
                from .tier_backend import Backend

                control = stack.enter_context(HiCache(args.controller, pages, args.cpu_pages))
                backend = Backend(TieredQwen(model, driver, control, args.cpu_pages))
    return tokenizer, min(driver.capacity, model.max_context), driver, backend, driver.stats()


class Serial(Serving):
    """Cancellation stops publication immediately. Reuse waits for physical retirement."""

    def __init__(self, args, executor, state):
        tokenizer, limit, driver, self.backend, self.pool = state
        super().__init__(driver, tokenizer, limit, args)
        self.mode = args.execution
        self.executor = executor
        self.extra = {}
        self.current = None
        self.stop = Stop()
        self.sample_cache = None
        self.last_sample = (frozenset(), frozenset())

    def submit(self, request_id, tokens, limit):
        if self.forward_in_progress or self.failed or self.stopping:
            return None
        rid = next(self.next_rid)
        completion = Completion(request_id, rid, len(tokens))
        self.active[rid] = completion
        self.request_ids[request_id] = rid
        self.submitted_requests += 1
        self.forward_in_progress = True
        self.observe(tokens)
        self.stop.clear()
        self.current = asyncio.create_task(self._run(rid, tokens, limit))
        return completion

    def cancel(self, completion):
        if self.active.get(completion.rid) is not completion:
            return False
        self.stop.set()
        self.publish(Event(completion.rid, None, True, "cancelled"))
        return True

    async def confirm_cancel(self, completion):
        current = self.current
        if not self.cancel(completion):
            return False
        # Suppress output immediately. Only the worker can settle a speculative
        # round. Its last stop check may already have authorized an exchange.
        if self.mode == "spec" and current is not None:
            await asyncio.shield(current)
        return not self.failed

    def _snapshot(self):
        pool = self.driver.stats()
        if any(pool[key] for key in ("active", "waiting", "pinned", "committed")):
            raise RuntimeError("worker failed to retire request")
        stats = self.backend.stats() if self.mode != "pd" else {}
        if self.sample_cache is not None:
            self.last_sample = self.sample_cache(self.backend.cache)
        return pool, {k: v for k, v in stats.items() if k not in pool}

    def metrics(self):
        return {"driver": self.pool, "execution": {
            "mode": self.mode, "stats": self.extra, "snapshot": "last_idle",
        }}

    async def inspect_cache(self, probe):
        # A cancelled request can leave the HTTP map before its DMA drains.
        # Only the single executor thread may use the scheduler's pipe.
        if self.forward_in_progress:
            return None
        return await asyncio.get_running_loop().run_in_executor(self.executor, probe, self.driver)

    def _generate(self, loop, rid, tokens, limit):
        terminal = None

        def emit(event):
            nonlocal terminal
            if event.rid != rid or terminal is not None:
                raise RuntimeError("invalid worker event order")
            if event.finished:
                terminal = event
            elif event.token is not None:
                loop.call_soon_threadsafe(self.publish, event)

        self.backend.generate(rid, tokens, limit, emit=emit, stopped=self.stop.is_set)
        if terminal is None:
            raise RuntimeError("worker returned without a terminal event")
        return terminal, self._snapshot()

    async def _run(self, rid, tokens, limit):
        loop = asyncio.get_running_loop()
        try:
            terminal, (self.pool, self.extra) = await loop.run_in_executor(
                self.executor, self._generate, loop, rid, tokens, limit,
            )
            self.publish(terminal)
        except Exception:
            self.fail()
        finally:
            self.forward_in_progress = False

    async def _flush(self, gpu_only):
        def clear():
            target = self.driver if self.mode == "pd" else self.backend
            ok = target.cache.flush_gpu() if gpu_only else target.flush()
            return ok, self._snapshot()

        try:
            ok, (self.pool, self.extra) = await asyncio.get_running_loop().run_in_executor(
                self.executor, clear,
            )
            if ok:
                self.observe(None)
            return ok
        except Exception:
            self.fail()
            return False
        finally:
            self.forward_in_progress = False

    async def flush(self, gpu_only=False):
        if self.forward_in_progress or self.failed or self.stopping:
            return False
        self.forward_in_progress = True
        self.current = asyncio.create_task(self._flush(gpu_only))
        return await asyncio.shield(self.current)


def install(app, args):
    async def runtime(application):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="model") as executor:
            loop = asyncio.get_running_loop()
            stack = ExitStack()
            try:
                state = await loop.run_in_executor(executor, open_worker, stack, args)
                service = Serial(args, executor, state)
                application[SERVICE] = service
                try:
                    yield
                finally:
                    service.stopping = True
                    service.stop.set()
                    if service.current:
                        await asyncio.shield(service.current)
            finally:
                await loop.run_in_executor(executor, stack.close)

    async def drop_gpu(request):
        service = request.app[SERVICE]
        if await service.flush(gpu_only=True):
            return web.json_response({"dropped": True})
        if service.failed:
            return error(503, "worker unavailable")
        return error(409, "worker busy")

    app.cleanup_ctx.append(runtime)
    if args.execution == "hicache" and getattr(args, "allow_gpu_cache_drop", False):
        app.router.add_post("/internal/drop_gpu", drop_gpu)
