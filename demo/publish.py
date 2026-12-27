"""Release only reviewed demo files. Authenticate on the publishing machine only."""
import argparse
import base64
import hashlib
import lzma
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

SPACE = "PeaBrane/rattle-sgl"
SHA = "89d679250cc4eae063fabb47091fe96ab45e2d1eca2e11215c1d2f266e9490b9"
PUBLIC = ("README.md", "requirements.txt", "app.py", "chat.py", "index.html")
ROOT = Path(__file__).parent / "space"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--publish", metavar="EXPECTED_HEAD")
    args = parser.parse_args()
    api = HfApi()
    info = api.space_info(SPACE)
    runtime = info.runtime
    if (api.whoami()["name"] != "PeaBrane" or info.sdk != "gradio"
            or (runtime.requested_hardware or runtime.hardware) != "zero-a10g"
            or runtime.hardware not in (None, "zero-a10g")):
        raise SystemExit("Expected the owner's free ZeroGPU Gradio Space")
    if args.binary:
        data = args.binary.read_bytes()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise SystemExit("Scheduler digest does not match checked release")
        payload = base64.b64encode(lzma.compress(data)).decode()
        existing = api.get_space_secrets(SPACE)
        for index, start in enumerate(range(0, len(payload), 24000)):
            name = f"SCHEDULER_{index}"
            if name in existing:
                continue
            try:
                api.add_space_secret(SPACE, name, payload[start:start+24000])
            except Exception as exc:
                response = getattr(exc, "response", None)
                code = getattr(response, "status_code", None)
                raise SystemExit(f"Could not set {name} ({type(exc).__name__}, HTTP {code})") from None
            print("Installed", name)
    if args.publish:
        if args.publish != info.sha:
            raise SystemExit("Review the updated Space before publishing")
        ops = []
        for name in PUBLIC:
            data = (ROOT / name).read_bytes()
            data.decode("utf-8")
            ops.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=data))
        print(api.create_commit(repo_id=SPACE, repo_type="space", parent_commit=info.sha,
                                operations=ops, commit_message="Serve Qwen3 chat on free ZeroGPU").oid)


if __name__ == "__main__":
    main()
