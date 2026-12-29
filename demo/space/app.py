"""Gradio Server with a streamed, bounded ZeroGPU chat route."""
import asyncio
from contextlib import asynccontextmanager, closing, nullcontext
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

import webtool
from chat import (CLOSE_THINK, KEY, Lane, MAX_DOCUMENT, MAX_GENERATION, MAX_PROMPT,
                  PAGES, WIDTH, StopSignal, TurnResponse, install, validate)
from toolplan import direct_only

if not spaces.zero.zerogpu_mode_enabled():
    raise RuntimeError("Free ZeroGPU is required")

HYBRID = False
if HYBRID:
    import gateway
    import helper
    from artifacts import install_agent

    MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
    REV = "bf77c3174f68ad409e1c2aa60daeb46e32d1c606"
else:
    MODEL = "Qwen/Qwen3-0.6B"
    REV = "c1899de289a04d12100db370d81485cdf75e47ca"
ROOT = tempfile.TemporaryDirectory(prefix="chat-")
BINARY = install(ROOT.name)
if HYBRID:
    AGENT = install_agent(ROOT.name)
    TOOLS = ROOT.name + "/tools.sock"
INDEX = Path("index.html").read_text()
TOKENIZER = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=False)
MODEL_GPU, loading = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=REV, dtype=torch.bfloat16, use_safetensors=True,
    attn_implementation="sdpa", trust_remote_code=False, output_loading_info=True,
)
if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
    raise RuntimeError("Checkpoint does not match the model")
CFG = MODEL_GPU.config
if HYBRID:
    if CFG.model_type != "nemotron_h" or CFG.num_hidden_layers != 52:
        raise RuntimeError("Unexpected hybrid architecture")
    if (TOKENIZER.encode("</think>", add_special_tokens=False) != [CLOSE_THINK]
            or TOKENIZER.decode([CLOSE_THINK], skip_special_tokens=True) != "</think>"):
        raise RuntimeError("Unexpected Nemotron thinking delimiter")
    KV_BYTES = None
else:
    KV_SHAPE = (PAGES * WIDTH, CFG.num_hidden_layers, 2, CFG.num_key_value_heads, CFG.head_dim)
    KV_BYTES = math.prod(KV_SHAPE) * 2
MODEL_GPU.eval().to("cuda")
print("Loaded", MODEL, REV, CFG.num_hidden_layers, "layers", flush=True)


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


def hybrid_forward(row):
    # A full prefill initializes convolution, SSM and attention together. Only
    # single-token decode may extend that state within this GPU allocation.
    past = None
    position = 0
    while row is not None:
        start, _, tokens = row
        if start != position or (position and len(tokens) != 1):
            raise RuntimeError("Hybrid state boundary mismatch")
        with torch.inference_mode():
            inputs = torch.tensor([tokens], device="cuda")
            result = MODEL_GPU(input_ids=inputs, past_key_values=past, use_cache=True,
                               logits_to_keep=1)
            past = result.past_key_values
            position += len(tokens)
            if past is None or past.get_seq_length() != position:
                raise RuntimeError("Incomplete hybrid state")
            logits = result.logits[0, -1]
            if not torch.isfinite(logits).all().item():
                raise RuntimeError("Nonfinite logits")
            token = logits.argmax().item()
        row = yield token


@spaces.GPU(**({"size": "xlarge", "duration": 35} if HYBRID else {"duration": 15}))
def gpu_steps(address, filename, row):
    worker = webtool.cold_batches(hybrid_forward, row) if HYBRID else forward(filename, row)
    with socket.socket(socket.AF_UNIX) as peer, closing(worker) as model:
        peer.settimeout(15)
        peer.connect(address)
        with peer.makefile("rb") as reader:
            token = next(model)
            while True:
                yield token
                line = reader.readline(16384)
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
    try:
        with helper.serve(TOOLS) if HYBRID else nullcontext():
            try:
                yield
            finally:
                for stop, task in list(running.values()):
                    stop.set()
                    await task
    finally:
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
    limit = 32768 + 2 * MAX_DOCUMENT if HYBRID and request.url.path == "/chat" else 32768
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, "Request too large.")
        data.extend(chunk)
    try:
        body = json.loads(data.decode("utf-8"))
        if len(data) > 32768 and (not isinstance(body, dict) or body.get("tool") != "search_document"):
            raise HTTPException(413, "Request too large.")
        return body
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
    return {"accepted": running[rid][0].set()}


async def produce(body, tokens, stop, events):
    global expiry
    loop = asyncio.get_running_loop()

    def emit(event):
        loop.call_soon_threadsafe(events.put_nowait, event)

    try:
        original = context.get()
        turn = copy(original)
        # ZeroGPU polls this while queued and when granting an allocation.
        # A failed agent must release a late grant without claiming visitor Stop.
        abort = Event()
        turn.disconnect_detector = lambda: abort.is_set() or stop.is_set() or original.disconnected()
        with context.set_context_var(turn):
            if HYBRID:
                await asyncio.to_thread(gateway.run, lane, TOKENIZER, body, stop, emit, AGENT, TOOLS, MODEL,
                                        abort=abort)
            else:
                await asyncio.to_thread(lane.generate, body["session"], tokens, body["max_tokens"], stop, emit,
                                        thinking=body.get("thinking", "off"))
    except webtool.InvalidTurn as exc:
        lane.reset()
        if stop._finish():
            events.put_nowait(dict(type="done", reason="cancelled", text=""))
        else:
            events.put_nowait(dict(type="error", message=str(exc)))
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
        validate(body, tools=webtool.MODES if HYBRID else (), nemotron=HYBRID)
    except UnicodeError:
        raise HTTPException(400, "Use valid Unicode.") from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    if running:
        raise HTTPException(429, "Rattle is serving another turn. Please try again shortly.")
    if body.get("tool") == "auto" and direct_only(body["messages"][-1]["content"]):
        del body["tool"]
    tokens = webtool.prompt_ids(TOKENIZER, body["messages"], tool=body.get("tool"),
                                thinking=body.get("thinking", "off") != "off")
    if len(tokens) > MAX_PROMPT:
        raise HTTPException(413, "This chat exceeds 1,024 tokens. Shorten it or start a new chat.")
    if expiry is not None:
        expiry.cancel()
    stop = StopSignal()
    events = asyncio.Queue(maxsize=MAX_GENERATION + 12)
    task = asyncio.create_task(produce(body, tokens, stop, events))
    running[body["id"]] = (stop, task)

    async def stream():
        last = {}
        while (event := await events.get()) is not None:
            # Stop can arrive while the HTTP writer is behind. Never send the
            # queued tail or repeat it in the cancelled turn's final snapshot.
            if HYBRID and stop.is_set():
                if event["type"] not in ("done", "error"):
                    continue
                if event["type"] == "done":
                    event.update(text=last.get("text", ""), completion_tokens=last.get("completion_tokens", 0))
                    if "reasoning" in event:
                        event["reasoning"] = last.get("reasoning", "")
            elif event["type"] == "update":
                last = event
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return TurnResponse(stream(), stop)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860, access_log=False)
