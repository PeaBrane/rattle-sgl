"""Space scheduler installation and HTTP disconnect handling."""
import base64
import hashlib
import lzma
import os
from pathlib import Path

from starlette.responses import StreamingResponse

DIGEST = "89d679250cc4eae063fabb47091fe96ab45e2d1eca2e11215c1d2f266e9490b9"


class TurnResponse(StreamingResponse):
    def __init__(self, content, stop):
        super().__init__(content, media_type="application/x-ndjson",
                         headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        self.stop = stop

    async def __call__(self, scope, receive, send):
        # A broken connection can fail the header write before the iterator starts.
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.stop.set()


def install(directory):
    encoded = "".join(os.environ.pop(f"SCHEDULER_{i}") for i in range(5))
    release = lzma.decompress(base64.b64decode(encoded, validate=True))
    if hashlib.sha256(release).hexdigest() != DIGEST:
        raise RuntimeError("Unrecognized scheduler release")
    binary = Path(directory) / "scheduler"
    binary.write_bytes(release)
    binary.chmod(0o700)
    return binary
