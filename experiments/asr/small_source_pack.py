"""Group a finished (native or portable) zipapp's unchanged Python sources for XZ compression.

To inspect without running the app, extract python/sources.zip.xz and decompress with xz first.
"""

import argparse
import io
import lzma
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import small_run
from . import small_source as source

HERE = Path(__file__).resolve().parent


def _block(files):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        for name, data in sorted(files.items()):
            archive.writestr(ZipInfo(name), data)
    filters = [
        {"id": lzma.FILTER_LZMA2, "preset": 6 | lzma.PRESET_EXTREME, "dict_size": 1 << 20, "pb": 0}
    ]
    return lzma.compress(buf.getvalue(), filters=filters)


def verify(archive):
    """Check the launcher and compare all modules with the local evaluator, without importing."""
    _, files = source.read(archive)
    if archive.read(source.INIT) != (HERE / "small_source.py").read_bytes():
        raise ValueError("Different source loader in package")
    for name, data in files.items():
        if name in source.STUBS:
            continue
        path = HERE / Path(name).name
        if not path.is_file() or path.read_bytes() != data:
            raise ValueError(f"Different decoder source in package: {name}")
    return files


def pack(app, output, max_bytes):
    if type(max_bytes) is not int or not 1 <= max_bytes <= small_run.LIMIT:
        raise ValueError(f"Expected a byte limit in [1, {small_run.LIMIT}]")
    if output.is_symlink() or output.suffix != ".pyz" or app.resolve() == output.resolve():
        raise ValueError("Choose a separate regular .pyz output")
    small_run.sizes(app)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "solid.pyz"
        with ZipFile(app) as base, ZipFile(target, "w") as archive:
            names = base.namelist()
            if len(names) != len(set(names)) or source.BLOCK in names:
                raise ValueError("Duplicate entries or sources already packed")
            files = {}
            for name in names:
                if small_run.is_source(name):
                    files[name] = base.read(name)
                else:
                    codec = base.getinfo(name).compress_type
                    archive.writestr(ZipInfo(name), base.read(name), codec, compresslevel=9)
            for name, data in source.STUBS.items():
                if name == source.INIT:
                    data = (HERE / "small_source.py").read_bytes()
                archive.writestr(ZipInfo(name), data, ZIP_DEFLATED, compresslevel=9)
            archive.writestr(ZipInfo(source.BLOCK), _block(files))
        with ZipFile(target) as check:
            if verify(check) != files:
                raise ValueError("Repacked sources differ")
        counts = small_run.sizes(target)
        if counts.total() >= max_bytes:
            raise ValueError(f"Package uses {counts.total()} bytes, must be below {max_bytes}")
        target.replace(output)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-bytes", type=int, required=True, help="Exclusive whole-file limit")
    report = pack(**vars(parser.parse_args()))
    print(dict(report), report.total(), "bytes")
