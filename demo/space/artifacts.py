"""The public chat companion release. The server has its own private installer."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

BUNDLE = "chat-agent-linux-x86_64.zip"
BUNDLE_SHA = "fbce87824cced64179b31f5596bd140b82d155ad73a2c86243fff253bfacc1ba"
PROGRAMS = {
    "rattle-space": "bca06235a49b92f16e76b3e2dbc6150aafdd2879273f3b148b7ec9d8fd3d516a",
    "agent": "dd3db1c70c707feed427f7647aed1b8656c4f1708d9b240b9cbccefe9ef4886c",
}


def verify(payload):
    if sha256(payload).hexdigest() != BUNDLE_SHA:
        raise ValueError("Unexpected chat agent release")
    with ZipFile(BytesIO(payload)) as archive:
        if archive.namelist() != [*PROGRAMS, "THIRD-PARTY.txt"]:
            raise ValueError("Unexpected chat agent files")
        programs = {name: archive.read(name) for name in PROGRAMS}
    for name, data in programs.items():
        if sha256(data).hexdigest() != PROGRAMS[name]:
            raise ValueError("Unexpected chat agent executable")
    return programs


def install_agent(directory):
    programs = verify(Path(__file__).with_name(BUNDLE).read_bytes())
    paths = []
    for name, data in programs.items():
        binary = Path(directory) / name
        with binary.open("xb") as output:
            output.write(data)
        binary.chmod(0o700)
        paths.append(binary)
    return tuple(paths)
