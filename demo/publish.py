"""Release only reviewed demo files. Authenticate on the publishing machine only."""
import argparse
import base64
import hashlib
import lzma
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

if __package__:
    from .space import artifacts, device
else:
    from space import artifacts, device

SPACE = "PeaBrane/rattle-sgl"
LITE = "PeaBrane/rattle-sgl-lite"
SHA = "89d679250cc4eae063fabb47091fe96ab45e2d1eca2e11215c1d2f266e9490b9"
SHARED = ("__init__", "engine", "chat", "answer", "webtool", "document", "calculate", "lookup",
          "toolplan", "rates", "weather")
AGENT = ("gateway", "provider", "helper")
PUBLIC = ("README.md", "requirements.txt", "app.py", "device.py", "hosting.py", "index.html",
          *(f"runtime/{name}.py" for name in SHARED))
ROOT = Path(__file__).parent / "space"


def release(nemotron):
    files = {}
    for name in PUBLIC:
        base = ROOT.parent.parent if name.startswith("runtime/") else ROOT
        files[name] = (base / name).read_text(encoding="utf-8")
    if nemotron:
        files["artifacts.py"] = (ROOT / "artifacts.py").read_text(encoding="utf-8")
        for module in AGENT:
            name = f"runtime/{module}.py"
            files[name] = (ROOT.parent.parent / name).read_text(encoding="utf-8")
        files["README.md"] = (ROOT.parent / "nemotron.md").read_text(encoding="utf-8")
        for name, old, new in (
            ("app.py", "HYBRID = False", "HYBRID = True"),
            ("index.html", "Qwen3 · 0.6B", "Nemotron 3 · 30B"),
            ("index.html", "Chat with Qwen3", "Chat with Nemotron 3 Nano"),
            ("index.html", 'id="search-control" hidden', 'id="search-control"'),
            ("index.html", 'id="cache" class="block"', 'id="cache" class="block" data-ephemeral'),
        ):
            if files[name].count(old) != 1:
                raise ValueError(f"Unexpected {name} template")
            files[name] = files[name].replace(old, new)
    return {name: content.encode() for name, content in files.items()}


def publish(api, space, head, model, binary=None, agent_bundle=None, executor=None):
    info = api.space_info(space)
    runtime = info.runtime
    if (api.whoami()["name"] != "PeaBrane" or info.sdk != "gradio"
            or (runtime.requested_hardware or runtime.hardware) != "zero-a10g"
            or runtime.hardware not in (None, "zero-a10g")):
        raise SystemExit("Expected the owner's free ZeroGPU Gradio Space")
    if not head or head != info.sha or info.id != space:
        raise SystemExit("Review the updated Space before publishing")
    files = release(model == "nemotron")
    if binary and set(f.rfilename for f in info.siblings) - {".gitattributes", "README.md"}:
        raise SystemExit("Install private release parts only on a reviewed empty Space")
    if (space, model) not in ((SPACE, "nemotron"), (LITE, "qwen")):
        raise SystemExit("Unexpected Space and model pairing")
    if model == "nemotron":
        if agent_bundle is None:
            raise SystemExit("Supply the reviewed chat agent bundle")
        payload = agent_bundle.read_bytes()
        artifacts.verify(payload)
        files[artifacts.BUNDLE] = payload
    elif agent_bundle is not None:
        raise SystemExit("Lite does not use the chat agent")
    if not executor:
        raise SystemExit("Supply the reviewed executor library")
    lib = executor.read_bytes()
    device.verify(lib)
    archive = BytesIO()
    with ZipFile(archive, "w") as bundle:
        bundle.writestr(ZipInfo(device.LIB), lib, compress_type=ZIP_DEFLATED)
    files[device.BUNDLE] = archive.getvalue()
    if binary:
        data = binary.read_bytes()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise SystemExit("Scheduler digest does not match checked release")
        payload = base64.b64encode(lzma.compress(data)).decode()
        existing = api.get_space_secrets(space)
        for index, start in enumerate(range(0, len(payload), 24000)):
            name = f"SCHEDULER_{index}"
            if name in existing:
                continue
            if api.space_info(space).sha != head:
                raise SystemExit("Space changed during release")
            try:
                api.add_space_secret(space, name, payload[start:start+24000])
            except Exception as exc:
                response = getattr(exc, "response", None)
                code = getattr(response, "status_code", None)
                raise SystemExit(f"Could not set {name} ({type(exc).__name__}, HTTP {code})") from None
            print("Installed", name)
    ops = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=data)
           for name, data in files.items()]
    # Remove only the old flat modules now shipped under runtime/.
    moved = {f"{module}.py" for module in (*SHARED, *AGENT)
             if f"runtime/{module}.py" in files} - {"engine.py", "answer.py", "__init__.py"}
    ops.extend(CommitOperationDelete(path_in_repo=name)
               for name in sorted(moved & {f.rfilename for f in info.siblings}))
    return api.create_commit(repo_id=space, repo_type="space", parent_commit=head,
                             operations=ops, commit_message=f"Serve {model} chat on free ZeroGPU").oid


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--executor", type=Path, required=True)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--agent-bundle", type=Path)
    parser.add_argument("--publish", metavar="EXPECTED_HEAD", required=True)
    parser.add_argument("--space", choices=(SPACE, LITE), default=SPACE)
    parser.add_argument("--model", choices=("qwen", "nemotron"), required=True)
    args = parser.parse_args()
    print(publish(HfApi(), args.space, args.publish, args.model, args.binary, args.agent_bundle, args.executor))
