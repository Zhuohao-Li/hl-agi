"""Read a bounded XZ of a standard source ZIP. Also serves as the packed package initializer."""

import atexit
import io
import lzma
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

BLOCK = "python/sources.zip.xz"
INIT = "experiments/asr/__init__.py"
STUBS = {
    "__main__.py": b"from experiments.asr.small_run import main\nmain()\n",
    "experiments/__init__.py": b"",
    INIT: b"",
}
LIMIT = 2 << 20


def read(app):
    """Inspect before installing. Never extract paths supplied by an archive."""
    names = app.namelist()
    if len(names) != len(set(names)) or BLOCK not in names:
        raise ValueError("Missing or duplicate source block")
    if {p for p in names if p.endswith((".py", ".pyc"))} != STUBS.keys():
        raise ValueError("Unexpected outer program")
    info = app.getinfo(BLOCK)
    if info.compress_type or info.file_size != info.compress_size or info.file_size > LIMIT:
        raise ValueError("Invalid source block")
    decoder = lzma.LZMADecompressor(lzma.FORMAT_XZ, memlimit=64 << 20)
    raw = decoder.decompress(app.read(info), max_length=LIMIT)
    if not decoder.eof or decoder.unused_data or decoder.check != lzma.CHECK_CRC64:
        raise ValueError("Expected one bounded, checked XZ source stream")
    with ZipFile(io.BytesIO(raw)) as source:
        files = {}
        for entry in source.infolist():
            name = entry.filename
            if (
                entry.compress_type
                or name != entry.orig_filename
                or name in files
                or (
                    name not in STUBS
                    and not re.fullmatch(r"experiments/asr/[a-z][a-z0-9_]*\.py", name)
                )
            ):
                raise ValueError(f"Invalid source member: {name}")
            files[name] = source.read(entry)
    if any(files.get(p) != data or p != INIT and app.read(p) != data for p, data in STUBS.items()):
        raise ValueError("Unexpected source launcher")
    if not {"experiments/asr/small_run.py", "experiments/asr/small_assets.py"} <= files.keys():
        raise ValueError("Missing decoder or cache verification module")
    return raw, files


if __name__ == "experiments.asr":
    # Keep normal zipimport and isolated mode. Only this package searches the
    # private ZIP. Do not add an unpacked directory to the process search path.
    with ZipFile(Path(__file__).parents[2]) as _archive:
        _raw, _ = read(_archive)
    _directory = TemporaryDirectory()
    atexit.register(_directory.cleanup)
    _zip = Path(_directory.name) / "sources.zip"
    with _zip.open("xb") as _output:
        _output.write(_raw)
    __spec__.submodule_search_locations[:] = [str(_zip / "experiments/asr")]
    del _raw, _
