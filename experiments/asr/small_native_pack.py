"""Add a locally built Apple silicon speech toolkit to a matching bilingual zipapp."""

import argparse
import lzma
import shutil
import subprocess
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


def _compress(data, arm64_bcj):
    if not arm64_bcj:
        return lzma.compress(data, format=lzma.FORMAT_XZ)
    # Python's encoder does not expose the ARM64 branch filter. Write a
    # standard XZ stream with 4-byte position contexts for aligned instructions.
    xz = shutil.which("xz")
    if not xz:
        raise FileNotFoundError("--arm64-bcj requires xz with ARM64 filter support")
    command = [
        xz,
        "--stdout",
        "--format=xz",
        "--threads=1",
        "--check=crc64",
        "--arm64",
        "--lzma2=preset=6e,dict=3MiB,lp=2,lc=1,pb=2",
    ]
    # Ignore host XZ_DEFAULTS and XZ_OPT. Check each file with the exact
    # Python decoder used at installation before writing it to the archive.
    try:
        packed = subprocess.check_output(command, input=data, env={"LC_ALL": "C"})
        restored = lzma.decompress(packed, format=lzma.FORMAT_XZ)
    except (subprocess.CalledProcessError, lzma.LZMAError) as exc:
        raise ValueError("--arm64-bcj requires ARM64 support in xz and Python's liblzma") from exc
    if restored != data:
        raise ValueError("ARM64 XZ round trip changed the native binary")
    return packed


def _payload(directory, *, arm64_bcj=False):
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
            data = _compress(data, arm64_bcj)
        elif not data.strip():
            raise ValueError("Missing native license text")
        yield "native/" + key, data


def pack(
    app,
    tools,
    output,
    max_bytes,
    *,
    compress_source=False,
    arm64_bcj=False,
    compress_licenses=False,
):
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
                if data and (
                    (compress_source and small_run.is_source(name))
                    or (compress_licenses and name in small_run.LICENSES)
                ):
                    archive.writestr(ZipInfo(name), data, ZIP_DEFLATED, compresslevel=9)
                else:
                    archive.writestr(ZipInfo(name), data)

            for entry in base.infolist():
                write(entry.filename, base.read(entry))
            write(MODULE, (HERE / "small_native.py").read_bytes())
            shared = native.shared_license(base)
            for key, data in _payload(tools.resolve(), arm64_bcj=arm64_bcj):
                if key == "native/" + native.LICENSES[0] and data == shared:
                    continue
                write(key, data)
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
    parser.add_argument(
        "--arm64-bcj",
        action="store_true",
        help="Use xz --arm64 at build time. Requires Python liblzma with ARM64 support to unpack.",
    )
    parser.add_argument(
        "--compress-licenses",
        action="store_true",
        help="Keep license files visible with ZIP DEFLATE",
    )
    report = pack(**vars(parser.parse_args()))
    print(dict(report), report.total(), "bytes")
