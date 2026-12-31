"""Exercise the native deployment layout without executing synthetic code."""

import io
import lzma
import struct
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from experiments.asr import small_assets, small_run
from experiments.asr import small_native as native


def _files():
    return {
        native.BIN: struct.pack("<8I", 0xFEEDFACF, 0x0100000C, 0, 2, 0, 0, 0, 0),
        native.LIB: struct.pack("<8I", 0xFEEDFACF, 0x0100000C, 0, 6, 0, 0, 0, 0),
        **{name: name.encode() for name in native.LICENSES},
    }


def _archive(target, files):
    with ZipFile(target, "w") as archive:
        for key, data in files.items():
            if key in (native.LIB, native.BIN):
                key += ".xz"
                data = lzma.compress(data, preset=0)
            archive.writestr("native/" + key, data)


@pytest.fixture
def apple(monkeypatch):
    monkeypatch.setattr(
        native.os, "uname", lambda: SimpleNamespace(sysname="Darwin", machine="arm64")
    )


def test_load_and_verify_one_private_dispatcher(tmp_path, apple):
    files = _files()
    target = io.BytesIO()
    _archive(target, files)
    folder = tmp_path / "native"
    with ZipFile(target) as archive:
        directory = native.unpack(archive, folder)
        with pytest.raises(FileExistsError):
            native.unpack(archive, folder)
    program = folder / native.BIN
    assert program.stat().st_mode & 0o111
    assert "gmm-init-mono" not in native.COMMANDS
    assert len(set(native.COMMANDS)) == len(native.COMMANDS)
    for name in native.COMMANDS:
        assert str((directory / name).readlink()) == program.name
        assert (directory / name).samefile(program)
    for key, data in files.items():
        assert (folder / key).read_bytes() == data
    original, counts = small_assets.inspect(tmp_path, ["package", "en"])
    assert counts["native"] == sum(map(len, files.values()))
    (tmp_path / ".ready").write_text("package en " + original)
    small_assets.verify(tmp_path, "package")
    program.chmod(0o644)
    with pytest.raises(ValueError, match="changed"):
        small_assets.verify(tmp_path, "package")


@pytest.mark.parametrize("change", ["swapped", "short", "missing", "extra", "empty"])
def test_bad_native_payload_never_installs_an_executable(tmp_path, apple, change):
    files = _files()
    if change == "swapped":
        files[native.LIB] = files[native.BIN]
    elif change == "short":
        files[native.BIN] = b""
    elif change == "missing":
        del files[native.LICENSES[1]]
    elif change == "extra":
        files["bin/extra"] = b"bad"
    else:
        files[native.LICENSES[0]] = b"  "
    stream = io.BytesIO()
    _archive(stream, files)
    with ZipFile(stream) as archive, pytest.raises(ValueError):
        native.unpack(archive, tmp_path / "native")
    assert not (tmp_path / "native/bin/fstcompile").exists()


def test_native_preparation_refuses_external_tools_or_wrong_architecture(tmp_path, monkeypatch):
    app = tmp_path / "native.pyz"
    _archive(app, _files())
    with pytest.raises(ValueError, match="--bin"):
        small_run.prepare(app, tmp_path / "bad", ["zh"], tmp_path)
    monkeypatch.setattr(
        native.os, "uname", lambda: SimpleNamespace(sysname="Darwin", machine="x86_64")
    )
    with pytest.raises(ValueError, match="Apple silicon"):
        small_run.prepare(app, tmp_path / "cross", ["en"], None)
    assert not (tmp_path / "cross/.ready").exists()
