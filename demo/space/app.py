"""Gradio Server with a streamed, bounded ZeroGPU chat route."""
import asyncio
from contextlib import asynccontextmanager, closing
from copy import copy
import json
import math
from pathlib import Path
import socket
import tempfile
from threading import Event

import spaces
from spaces.zero import ZeroGPUMiddleware, ZeroGPUQuotaExceeded, ZeroGPUPendingCreditsExceeded, context
import gradio as gr
from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import uvicorn

from chat import KEY, Lane, MAX_PROMPT, PAGES, WIDTH, TurnResponse, install, validate

if not spaces.zero.zerogpu_mode_enabled():
    raise RuntimeError("Free ZeroGPU is required")

MODEL = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"
ROOT = tempfile.TemporaryDirectory(prefix="chat-")
BINARY = install(ROOT.name)
INDEX = Path("index.html").read_text()
TOKENIZER = AutoTokenizer.from_pretrained(MODEL, revision=REV)
MODEL_GPU = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=REV, dtype=torch.bfloat16, use_safetensors=True,
    attn_implementation="sdpa",
).eval().to("cuda")
CFG = MODEL_GPU.config
KV_SHAPE = (PAGES * WIDTH, CFG.num_hidden_layers, 2, CFG.num_key_value_heads, CFG.head_dim)
KV_BYTES = math.prod(KV_SHAPE) * 2


def slot_ids(table, length):
    return torch.tensor([table[i // WIDTH] * WIDTH + i % WIDTH for i in range(length)],
                        dtype=torch.long, device="cpu")


def forward(filename, row):
    # Each GPU grant has fresh device KV. Only a completed turn may update the host pages.
    if row[0] and Path(filename).stat().st_size != KV_BYTES:
        raise RuntimeError("Incomplete KV backing file")
    host = torch.from_file(filename, shared=True, size=math.prod(KV_SHAPE),
                           dtype=torch.bfloat16, device="cpu").view(KV_SHAPE)
    past = DynamicCache(config=CFG)
    start, pages, _ = row
    if start:
        block = host.index_select(0, slot_ids(pages, start)).to("cuda").permute(1, 2, 3, 0, 4)
        for i, layer in enumerate(block):
            past.update(layer[0:1], layer[1:2], i)
    while row is not None:
        pos, pages, tokens = row
        if pos != past.get_seq_length():
            raise RuntimeError("Cache boundary mismatch")
        with torch.inference_mode():
            inputs = torch.tensor([tokens], device="cuda")
            result = MODEL_GPU(input_ids=inputs, past_key_values=past, use_cache=True,
                               logits_to_keep=1)
            token = result.logits[0, -1].argmax().item()
        row = yield token
    with torch.inference_mode():
        end = past.get_seq_length()
        indices = slot_ids(pages, end)[start:]
        suffix = torch.stack([torch.cat((layer.keys, layer.values), dim=0)[:, :, start:]
                              for layer in past.layers])
        host.index_copy_(0, indices, suffix.permute(3, 0, 1, 2, 4).cpu())


@spaces.GPU(duration=15)
def gpu_steps(address, filename, row):
    with socket.socket(socket.AF_UNIX) as peer, closing(forward(filename, row)) as model:
        peer.settimeout(15)
        peer.connect(address)
        with peer.makefile("rb") as reader:
            token = next(model)
            while True:
                yield token
                line = reader.readline(8192)
                if not line:
                    return
                try:
                    token = model.send(json.loads(line))
                except StopIteration:
                    return


def steps(filename, row):
    # Spaces 0.52 streams yields in one direction. Send plans back over a private socket.
    with tempfile.TemporaryDirectory(dir=ROOT.name) as directory, socket.socket(socket.AF_UNIX) as server:
        address = directory + "/plans"
        server.bind(address)
        server.listen(1)
        server.settimeout(3)
        with closing(gpu_steps(address, filename, row)) as stream:
            token = next(stream)
            peer, _ = server.accept()
            with peer:
                while True:
                    plan = yield token
                    peer.sendall(json.dumps(plan).encode() + b"\n")
                    try:
                        token = next(stream)
                    except StopIteration:
                        if plan is not None:
                            raise RuntimeError("Worker ended early") from None
                        return


def decode(tokens):
    return TOKENIZER.decode(tokens, skip_special_tokens=True).rstrip("\ufffd")


eos = MODEL_GPU.generation_config.eos_token_id
lane = Lane(BINARY, steps, decode, set(eos if isinstance(eos, list) else [eos]), KV_BYTES)
running = {}
expiry = None


@asynccontextmanager
async def lifespan(app):
    yield
    for stop, task in list(running.values()):
        stop.set()
        await task
    lane.reset()
    ROOT.cleanup()


app = gr.Server(title="Rattle Chat", openapi_url=None, docs_url=None, redoc_url=None,
                lifespan=lifespan)
app.add_middleware(ZeroGPUMiddleware)


@app.get("/")
async def home():
    return HTMLResponse(INDEX, headers={"Cache-Control": "no-store",
                         "Content-Security-Policy": "default-src 'none'; connect-src 'self'; "
                         "script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
                         "base-uri 'none'; form-action 'none'"})


async def read_body(request):
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        raise HTTPException(415, "Send a JSON request.")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 32768:
            raise HTTPException(413, "Request too large.")
        data.extend(chunk)
    try:
        return json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):
        raise HTTPException(400, "Invalid JSON.") from None


@app.post("/stop")
async def cancel(request: Request):
    body = await read_body(request)
    rid = body.get("id") if isinstance(body, dict) else None
    if not isinstance(rid, str) or not KEY.fullmatch(rid):
        raise HTTPException(400, "Invalid request identifier.")
    if rid not in running:
        return {"accepted": False}
    running[rid][0].set()
    return {"accepted": True}


async def produce(body, tokens, stop, events):
    global expiry
    loop = asyncio.get_running_loop()

    def emit(event):
        loop.call_soon_threadsafe(events.put_nowait, event)

    try:
        original = context.get()
        turn = copy(original)
        turn.disconnect_detector = lambda: stop.is_set() or original.disconnected()
        with context.set_context_var(turn):
            await asyncio.to_thread(lane.generate, body["session"], tokens, body["max_tokens"], stop, emit)
    except ZeroGPUQuotaExceeded as exc:
        message = "ZeroGPU quota reached. Please try again later."
        if "runs limit" in str(exc):
            message = "ZeroGPU’s request limit was reached. Please try again later."
        events.put_nowait(dict(type="error", code="quota", message=message))
    except ZeroGPUPendingCreditsExceeded:
        events.put_nowait(dict(type="error", message="ZeroGPU is at capacity. Please try again later."))
    except Exception as exc:
        lane.reset()
        print("Generation interrupted", type(exc).__name__, flush=True)
        events.put_nowait(dict(type="error", message="GPU unavailable. Please try again shortly."))
    finally:
        running.pop(body["id"])
        expiry = loop.call_later(180, lane.reset)
        events.put_nowait(None)


@app.post("/chat")
async def chat(request: Request):
    body = await read_body(request)
    try:
        validate(body)
    except UnicodeError:
        raise HTTPException(400, "Use valid Unicode.") from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    if running:
        raise HTTPException(429, "Rattle is serving another turn. Please try again shortly.")
    prompt = TOKENIZER.apply_chat_template(body["messages"], add_generation_prompt=True,
                                            tokenize=False, enable_thinking=False)
    tokens = TOKENIZER.encode(prompt, add_special_tokens=False)
    if len(tokens) > MAX_PROMPT:
        raise HTTPException(413, "This chat exceeds 1,024 tokens. Shorten it or start a new chat.")
    if expiry is not None:
        expiry.cancel()
    stop = Event()
    events = asyncio.Queue(maxsize=140)
    task = asyncio.create_task(produce(body, tokens, stop, events))
    running[body["id"]] = (stop, task)

    async def stream():
        while (event := await events.get()) is not None:
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return TurnResponse(stream(), stop)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860, access_log=False)
