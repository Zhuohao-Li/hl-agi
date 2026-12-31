"""Add a locally built Apple silicon speech toolkit to a matching bilingual zipapp."""

import argparse
import lzma
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import small_native as native
from . import small_run

HERE = Path(__file__).resolve().parent
MODULE = "experiments/asr/small_native.py"


def _check_program(archive):
    entries = archive.namelist()
    names = set(entries)
    if len(names) != len(entries) or MODULE in names or any(p.startswith("native/") for p in names):
        raise ValueError("Expected an application without duplicate members or native tools")
    if not {"__main__.py", "acoustic/en.sat", "acoustic/zh.sat"} <= names:
        raise ValueError("Expected a complete bilingual application")
    for module in ("small_run.py", "small_assets.py", "kaldi_setup.py"):
        name = "experiments/asr/" + module
        if name not in names or archive.read(name) != (HERE / module).read_bytes():
            raise ValueError(f"Rebuild the application with this version of {module}")


def _payload(directory):
    program = directory / native.BIN
    for command in native.COMMANDS:
        path = program.parent / command
        if not path.is_symlink() or path.readlink() != Path(program.name):
            raise ValueError(f"Missing native command alias for {command}")
    for key in native.PAYLOAD:
        name = key.removesuffix(".xz")
        path = directory / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing or linked native payload {name}")
        data = path.read_bytes()
        if name != key:
            native.check_macho(data, name)
            data = lzma.compress(data, format=lzma.FORMAT_XZ)
        elif not data.strip():
            raise ValueError("Missing native license text")
        yield "native/" + key, data


def pack(app, tools, output, max_bytes, *, compress_source=False):
    if type(max_bytes) is not int or not 1 <= max_bytes <= small_run.LIMIT:
        raise ValueError(f"Expected a byte limit in [1, {small_run.LIMIT}]")
    if output.is_symlink() or output.suffix != ".pyz" or app.resolve() == output.resolve():
        raise ValueError("Choose a separate regular .pyz output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "native.pyz"
        small_run.sizes(app)
        with ZipFile(app) as base, ZipFile(target, "w") as archive:
            _check_program(base)

            def write(name, data):
                # zipimport can load deflated .py files directly, including in isolated mode.
                if compress_source and data and small_run.is_source(name):
                    archive.writestr(ZipInfo(name), data, ZIP_DEFLATED, compresslevel=9)
                else:
                    archive.writestr(ZipInfo(name), data)

            for entry in base.infolist():
                write(entry.filename, base.read(entry))
            write(MODULE, (HERE / "small_native.py").read_bytes())
            shared = native.shared_license(base)
            for key, data in _payload(tools.resolve()):
                if key == "native/" + native.LICENSES[0] and data == shared:
                    continue
                archive.writestr(ZipInfo(key), data)
        counts = small_run.sizes(target)
        if counts.total() >= max_bytes:
            raise ValueError(f"Package uses {counts.total()} bytes, must be below {max_bytes}")
        target.replace(output)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("app", "tools", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--max-bytes", type=int, required=True, help="Exclusive whole-file limit")
    parser.add_argument(
        "--compress-source", action="store_true", help="Store Python modules with ZIP DEFLATE"
    )
    report = pack(**vars(parser.parse_args()))
    print(dict(report), report.total(), "bytes")
