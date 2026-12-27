"""Run one Dynamo 1.8 unified worker beside a private Rattle token server."""

import argparse
import asyncio
from contextlib import suppress
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
import uuid

import aiohttp
from dynamo.common.backend import EngineConfig, LLMEngine, LlmRegistration, WorkerConfig
from dynamo.common.backend.health_check import build_health_check_payload
from dynamo.common.backend.publisher import ComponentSnapshot, ZmqSource
from dynamo.common.backend.run import run
from dynamo.common.utils.token_ids import normalize_request_token_ids
from dynamo.llm.exceptions import InvalidArgument, StreamIncomplete, WorkerOverloaded, WorkerUnavailable
from tokenizers import Tokenizer


LOG = logging.getLogger(__name__)


@dataclass
class Flight:
    # A late DELETE must never hit a retry with the same Dynamo context ID.
    rid: str = field(default_factory=lambda: uuid.uuid4().hex)
    submitted: bool = False
    cancelled: bool = False


def generation_limit(request, info):
    sampling = request.get("sampling_options") or {}
    stop = request.get("stop_conditions") or {}
    output = request.get("output_options") or {}
    routing = request.get("routing") or {}
    if any(request.get(name) for name in (
        "prompt_embeds", "multi_modal_data", "prefill_result", "bootstrap_info",
        "encoder_result", "staged_kv_cleanup",
    )) or routing.get("lora_name"):
        raise InvalidArgument("only aggregated text requests are supported")
    extra = request.get("extra_args") or {}
    if extra.keys() - {"request_type"}:
        raise InvalidArgument("unsupported engine arguments")
    defaults = {
        "temperature": 0, "n": 1, "best_of": 1, "frequency_penalty": 0, "presence_penalty": 0,
        "repetition_penalty": 1, "min_p": 0, "top_p": 1, "use_beam_search": False,
        "include_stop_str_in_output": False, "logit_bias": {},
    }
    for name, value in sampling.items():
        if value is None or value == defaults.get(name):
            continue
        if name == "top_k" and value in (-1, 0, 1):
            continue
        raise InvalidArgument(f"unsupported sampling option {name} for greedy decoding")
    if any(output.get(key) is not None for key in ("logprobs", "prompt_logprobs")):
        raise InvalidArgument("logprobs are unsupported")
    if stop.get("ignore_eos") and not info["ignore_eos"]:
        raise InvalidArgument("ignore_eos requires a worker configured to ignore EOS")
    if (stop.get("stop") or stop.get("stop_token_ids") or stop.get("stop_token_ids_visible")
            or stop.get("min_tokens") or stop.get("max_thinking_tokens") is not None
            or set(stop.get("stop_token_ids_hidden") or []) - set(request.get("eos_token_ids") or [])):
        raise InvalidArgument("only model EOS and max_tokens stopping are supported")
    limit = stop.get("max_tokens")
    if limit is None:
        limit = 16
    prompt = request["token_ids"]
    if not prompt or limit < 1 or len(prompt) + limit - 1 > info["context_length"]:
        raise InvalidArgument("request is empty or exceeds the worker context")
    if any(not 0 <= token < info["vocab_size"] for token in prompt):
        raise InvalidArgument("invalid prompt token")
    return limit


def read_frame(line, vocab_size, prompt_len, count, limit):
    try:
        frame = json.loads(line)
    except ValueError as exc:
        raise StreamIncomplete("invalid worker JSON") from exc
    if not isinstance(frame, dict) or frame.get("index") != 0:
        raise StreamIncomplete("worker returned an error or unsupported choice")
    ids = frame.get("token_ids")
    if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < vocab_size for i in ids):
        raise StreamIncomplete("invalid token IDs")
    count += len(ids)
    reason = frame.get("finish_reason")
    if count > limit or reason not in (None, "length", "stop", "cancelled"):
        raise StreamIncomplete("invalid token count or finish reason")
    if reason is None:
        if not ids or "completion_usage" in frame:
            raise StreamIncomplete("invalid intermediate frame")
    elif (reason == "length" and count != limit) or frame.get("completion_usage") != {
        "prompt_tokens": prompt_len, "completion_tokens": count, "total_tokens": prompt_len + count,
    }:
        raise StreamIncomplete("worker terminal usage mismatch")
    return frame


class RattleEngine(LLMEngine):
    def __init__(self, args):
        self.args = args
        self.active = {}
        self.publisher = None
        self.metrics_task = None
        self.client = None
        self.control = None

    @classmethod
    async def from_args(cls, argv=None):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--worker-url", required=True)
        parser.add_argument("--model-name", type=Path, required=True, help="local HF model directory")
        parser.add_argument("--served-model-name", required=True)
        parser.add_argument("--namespace", default="rattle")
        parser.add_argument("--discovery-backend", choices=("file", "etcd"), default="file")
        parser.add_argument("--kv-events", help="local worker ZMQ PUB endpoint")
        args = parser.parse_args(argv)
        for scheme, url in (("http", args.worker_url), ("tcp", args.kv_events)):
            if url is None:
                continue
            match = re.fullmatch(rf"{scheme}://127\.0\.0\.1:([0-9]{{1,5}})", url)
            if not match or not 0 < int(match[1]) <= 65535:
                parser.error(f"expected {scheme}://127.0.0.1:PORT")
        if not args.model_name.is_dir():
            parser.error("--model-name must identify a local tokenizer directory")
        args.model_name = str(args.model_name.resolve())
        return cls(args), WorkerConfig(
            namespace=args.namespace, component="rattle", endpoint="generate",
            model_name=args.model_name, served_model_name=args.served_model_name,
            endpoint_types="chat,completions", discovery_backend=args.discovery_backend,
            request_plane="tcp", response_plane="tcp", event_plane="zmq",
        )

    async def start(self, worker_id):
        tokenizer = Tokenizer.from_file(str(Path(self.args.model_name) / "tokenizer.json"))
        self.client = aiohttp.ClientSession(
            base_url=self.args.worker_url, timeout=aiohttp.ClientTimeout(total=None, connect=3, sock_read=120),
        )
        try:
            # A full pool of generation streams must not block aborts or metrics.
            self.control = aiohttp.ClientSession(base_url=self.args.worker_url)
            info = self.info = await self.get("/internal/info")
            if (info["model"] != self.args.served_model_name
                    or info["vocab_size"] != tokenizer.get_vocab_size()):
                raise RuntimeError("worker alias or tokenizer vocabulary mismatch")
            config = EngineConfig(
                model=self.args.model_name, served_model_name=info["model"],
                llm=LlmRegistration(
                    context_length=info["context_length"], kv_cache_block_size=info["page_size"],
                    total_kv_blocks=info["num_pages"], max_num_seqs=info["batch_size"],
                    max_num_batched_tokens=info["batch_size"] * info["chunk_size"],
                ),
            )
        except BaseException:
            await self.cleanup()
            raise
        self.metrics_task = asyncio.create_task(self.publish_metrics())
        return config

    async def get(self, route):
        async with self.control.get(route, timeout=3, allow_redirects=False) as response:
            if response.status != 200:
                raise WorkerUnavailable(f"worker {route} failed with HTTP {response.status}")
            return await response.json()

    async def health_check_payload(self):
        return build_health_check_payload(1, extras={
            "stop_conditions": {"max_tokens": 1, "ignore_eos": self.info["ignore_eos"]},
        })

    async def kv_event_sources(self):
        return [ZmqSource(self.args.kv_events)] if self.args.kv_events else []

    def component_metrics_dp_ranks(self):
        return [0]

    def attach_snapshot_publisher(self, publisher):
        self.publisher = publisher

    async def publish_metrics(self):
        total = self.info["num_pages"]
        while True:
            await asyncio.sleep(0.2)
            if self.publisher is None:
                continue
            try:
                stats = (await self.get("/metrics"))["driver"]
                # Idle cached pages are resident but evictable. Only pins block allocation.
                self.publisher.publish(0, ComponentSnapshot(
                    kv_used_blocks=stats["pinned"], kv_total_blocks=total,
                    gpu_cache_usage=(total - stats["free"]) / total, dp_rank=0,
                ))
            except (aiohttp.ClientError, TimeoutError, WorkerUnavailable) as exc:
                LOG.warning("skipping worker snapshot: %s", exc)

    async def abort(self, context):
        flight = self.active.get(context.id())
        if flight is None or flight.cancelled:
            return
        flight.cancelled = True
        if flight.submitted:
            await self.cancel(flight)

    async def cancel(self, flight):
        try:
            async with self.control.delete(
                f"/v1/completions/{flight.rid}", timeout=3, allow_redirects=False,
            ) as response:
                if response.status not in (200, 404):
                    LOG.warning("worker cancellation returned HTTP %s", response.status)
        except (aiohttp.ClientError, TimeoutError) as exc:
            LOG.warning("worker cancellation failed: %s", exc)

    async def generate(self, request, context):
        normalize_request_token_ids(request)
        limit = generation_limit(request, self.info)
        prompt = request["token_ids"]
        key = context.id()
        if key in self.active:
            raise InvalidArgument("duplicate active Dynamo request ID")
        if context.is_stopped():
            yield {"index": 0, "token_ids": [], "finish_reason": "cancelled"}
            return
        if len(self.active) >= self.client.connector.limit:
            raise WorkerOverloaded("Rattle sidecar at capacity")
        flight = self.active[key] = Flight()
        payload = {"request_id": flight.rid, "prompt": prompt, "max_tokens": limit}
        finished = False
        count = 0
        try:
            async with self.client.post("/internal/generate", json=payload, allow_redirects=False) as response:
                if response.status == 429:
                    raise WorkerOverloaded("Rattle queue full")
                if response.status == 400:
                    raise InvalidArgument("Rattle rejected generation parameters")
                if response.status != 200:
                    raise WorkerUnavailable(f"worker returned HTTP {response.status}")
                flight.submitted = True
                while not flight.cancelled and not context.is_stopped():
                    line = await response.content.readline()
                    if not line:
                        raise StreamIncomplete("worker closed before terminal frame")
                    if flight.cancelled or context.is_stopped():
                        break
                    frame = read_frame(line, self.info["vocab_size"], len(prompt), count, limit)
                    count += len(frame["token_ids"])
                    if frame.get("finish_reason"):
                        finished = True
                        break
                    yield frame
        except aiohttp.ClientError as exc:
            error = StreamIncomplete if flight.submitted else WorkerUnavailable
            raise error("worker transport failed") from exc
        finally:
            del self.active[key]
            if flight.submitted and not finished:
                await self.cancel(flight)
        # Dynamo can stop polling at the terminal. Release the HTTP stream and ID first.
        yield frame if finished else {"index": 0, "token_ids": [], "finish_reason": "cancelled"}

    async def cleanup(self):
        if self.metrics_task is not None:
            self.metrics_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.metrics_task
        if self.client is not None:
            await self.client.close()
        if self.control is not None:
            await self.control.close()


if __name__ == "__main__":
    run(RattleEngine)
