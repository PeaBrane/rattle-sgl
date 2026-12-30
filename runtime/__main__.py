"""Run a single local chat turn with the Rattle scheduler and a CUDA model."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import chat, gateway, helper, webtool


def executable(name):
    path = Path(name).expanduser().resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise argparse.ArgumentTypeError(f"Expected an executable file at {path}")
    return path


def request(args):
    hybrid = args.model == "nemotron"
    if not hybrid and (args.thinking != "off" or args.tool or args.bridge or args.controller):
        raise ValueError("Thinking and agent tools require --model nemotron.")
    if bool(args.bridge) != bool(args.controller) or (args.tool and not args.bridge):
        raise ValueError("Supply both --bridge and --controller for agent turns.")
    if bool(args.document) != (args.tool == "search_document"):
        raise ValueError("Use --document together with --tool search_document.")
    body = dict(id=str(uuid4()), session=str(uuid4()), max_tokens=args.max_tokens,
                messages=[{"role": "user", "content": args.prompt}])
    if hybrid:
        body["thinking"] = args.thinking
    if args.tool:
        body["tool"] = args.tool
    if args.document:
        with args.document.open("rb") as file:
            data = file.read(chat.MAX_DOCUMENT + 1)
        if len(data) > chat.MAX_DOCUMENT:
            raise ValueError("Choose a UTF-8 text file up to 128 KiB.")
        body["document"] = data.decode("utf-8")
    chat.validate(body, tools=webtool.MODES if hybrid else (), nemotron=hybrid)
    return body


def run(args, body, emit):
    # Parse and validate the request before importing CUDA dependencies.
    from .engine import Engine

    engine = Engine(hybrid=args.model == "nemotron")
    tokens = webtool.prepare(engine.tokenizer, body)
    if len(tokens) > chat.MAX_PROMPT:
        raise ValueError(f"Prompt exceeds {chat.MAX_PROMPT} tokens.")

    def decode(ids):
        return engine.tokenizer.decode(ids, skip_special_tokens=True).rstrip("\ufffd")

    stop = chat.StopSignal(timeout=None)
    with TemporaryDirectory(prefix="rattle-chat-") as root:
        lane = chat.Lane(args.scheduler, engine.steps, decode, engine.eos, engine.kv_bytes,
                         cache_dir=Path(root))
        try:
            if args.bridge:
                socket = Path(root) / "tools.sock"
                with helper.serve(socket):
                    gateway.run(lane, engine.tokenizer, body, stop, emit,
                                (args.bridge, args.controller), socket, engine.model_name)
                return
            lane.generate(body["session"], tokens, body["max_tokens"], stop, emit,
                          thinking=body.get("thinking", "off"))
        finally:
            lane.reset()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m runtime", description=__doc__)
    parser.add_argument("--scheduler", required=True, type=executable, help="checked sgl executable")
    parser.add_argument("--model", choices=("qwen", "nemotron"), default="qwen")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=int, default=chat.MAX_OUTPUT)
    parser.add_argument("--thinking", choices=chat.THINKING, default="off")
    parser.add_argument("--bridge", type=executable, help="rattle-space executable")
    parser.add_argument("--controller", type=executable, help="checked agent executable")
    parser.add_argument("--tool", choices=sorted(webtool.MODES))
    parser.add_argument("--document", type=Path, help="local UTF-8 text file for search_document")
    parser.add_argument("--json", action="store_true", help="stream one JSON event per line")
    args = parser.parse_args(argv)

    def emit(event):
        if args.json:
            print(json.dumps(event, ensure_ascii=False), flush=True)
        elif event["type"] == "done":
            print(event["text"])
        elif event["type"] == "search":
            for result in event.get("results", [event]):
                for source in result.get("sources", ()):
                    print(source["title"], source["url"], file=sys.stderr)

    try:
        body = request(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    try:
        run(args, body, emit)
    except (ImportError, OSError, RuntimeError, ValueError, webtool.InvalidTurn) as error:
        parser.exit(1, f"Chat failed. {error}\n")


if __name__ == "__main__":
    main()
