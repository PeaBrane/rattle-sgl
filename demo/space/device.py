"""Immutable Linux build of the shared Rust model executor."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

LIB = "libsgl_executor.so"
BUNDLE = "executor-linux-x86_64.zip"
DIGEST = "1d33888a7327e01182036983fc92462533c108a1ba29d80534368894bc187962"


def verify(data):
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unrecognized native executor release")


def executor(directory):
    with ZipFile(Path(__file__).with_name(BUNDLE)) as archive:
        data = archive.read(LIB)
    verify(data)
    target = Path(directory) / LIB
    with target.open("xb") as stream:
        stream.write(data)
    return target
