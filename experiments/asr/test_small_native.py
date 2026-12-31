"""Exercise the native deployment layout without executing synthetic code."""

import hashlib
import io
import lzma
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZIP_LZMA, ZIP_STORED, ZipFile

import pytest

from experiments.asr import small_assets, small_bundle, small_native_pack, small_run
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


@pytest.fixture
def inputs(tmp_path):
    app = tmp_path / "base.pyz"
    acoustic = tmp_path / "assets/acoustic"
    acoustic.mkdir(parents=True)
    for lang in ("en", "zh"):
        (acoustic / (lang + ".sat")).write_bytes(b"model")
    small_bundle._write(app, acoustic.parent)
    tools = tmp_path / "tools"
    for name, data in _files().items():
        path = tools / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    program = tools / native.BIN
    program.chmod(0o755)
    for name in native.COMMANDS:
        (program.parent / name).symlink_to(program.name)
    return app, tools, tmp_path / "installed.pyz"


def test_reuse_original_model_bytes_and_count_native_source_tools_and_licenses(inputs, apple):
    app, tools, output = inputs
    original = app.read_bytes()
    counts = small_native_pack.pack(app, tools, output, 10_000_000)
    assert output.stat().st_size == counts.total() > len(original) + counts["native"]
    with ZipFile(app) as before, ZipFile(output) as after:
        for path in before.namelist():
            assert before.read(path) == after.read(path)
        assert counts["native"] == sum(len(after.read("native/" + f)) for f in native.PAYLOAD)
        for name in native.LICENSES:
            assert after.read("native/" + name) == (tools / name).read_bytes()
        native.unpack(after, tools.parent / "restore")
    info = subprocess.check_output([sys.executable, "-I", output, "info"], cwd=tools, text=True)
    assert f"native {counts['native']}\n" in info
    assert info.endswith(f"total {counts.total()}\n")
    assert app.read_bytes() == original
    duplicate = tools.parent / "copy.pyz"
    small_native_pack.pack(app, tools, duplicate, counts.total() + 1)
    assert duplicate.read_bytes() == output.read_bytes()
    with pytest.raises(ValueError, match="must be below"):
        small_native_pack.pack(app, tools, duplicate, counts.total())
    assert duplicate.read_bytes() == output.read_bytes()
    with pytest.raises(ValueError, match="duplicate"):
        small_native_pack.pack(output, tools, duplicate, 10_000_000)


def test_guard_native_program_inputs(inputs):
    app, tools, output = inputs
    with pytest.raises(ValueError, match="separate"):
        small_native_pack.pack(app, tools, app, 10_000_000)
    with pytest.raises(ValueError, match="limit"):
        small_native_pack.pack(app, tools, output, 0)
    (tools / "bin/fstcompile").unlink()
    with pytest.raises(ValueError, match="alias"):
        small_native_pack.pack(app, tools, output, 10_000_000)
    assert not output.exists()
    with ZipFile(app, "w") as partial:
        for path in ("__main__.py", "acoustic/en.sat", "acoustic/zh.sat"):
            partial.writestr(path, b"data")
    with pytest.raises(ValueError, match="Rebuild"):
        small_native_pack.pack(app, tools, output, 10_000_000)


def test_arm64_filter_is_optional_and_checks_the_installed_bytes(inputs, monkeypatch):
    app, tools, output = inputs
    monkeypatch.setattr(shutil, "which", lambda _: None)
    small_native_pack.pack(app, tools, output, 10_000_000, compress_source=True)
    frozen = output.read_bytes()
    with pytest.raises(FileNotFoundError, match="requires xz"):
        small_native_pack.pack(app, tools, output, 10_000_000, arm64_bcj=True)
    monkeypatch.setattr(shutil, "which", lambda _: "/tools/xz")
    for result, message in ((b"invalid", "liblzma"), (lzma.compress(b"changed"), "round trip")):
        monkeypatch.setattr(subprocess, "check_output", lambda *a, data=result, **kw: data)
        with pytest.raises(ValueError, match=message):
            small_native_pack.pack(app, tools, output, 10_000_000, arm64_bcj=True)
        assert output.read_bytes() == frozen


def test_failed_native_decompression_explains_the_filter_requirement(inputs, monkeypatch):
    app, tools, output = inputs
    small_native_pack.pack(app, tools, output, 10_000_000)

    def unsupported(*args, **kwargs):
        raise lzma.LZMAError("Unsupported options")

    monkeypatch.setattr(lzma, "decompress", unsupported)
    folder = tools.parent / "installed"
    with ZipFile(output) as archive, pytest.raises(ValueError, match="liblzma.*ARM64"):
        native.unpack(archive, folder)
    assert not (folder / native.BIN).exists()


def test_standard_arm64_stream_needs_no_external_decoder(inputs, apple, monkeypatch):
    xz = shutil.which("xz")
    if not xz or b"--arm64" not in subprocess.check_output(
        [xz, "--long-help"], env={"LC_ALL": "C"}
    ):
        pytest.skip("No xz ARM64 encoder")
    stream = subprocess.check_output(
        [xz, "-T1", "--arm64", "--lzma2", "-c"], input=b"probe", env={"LC_ALL": "C"}
    )
    try:
        lzma.decompress(stream)
    except lzma.LZMAError:
        pytest.skip("No ARM64 decoder in Python's liblzma")
    app, tools, output = inputs
    monkeypatch.setenv("XZ_OPT", "--invalid-option")
    counts = small_native_pack.pack(
        app, tools, output, 10_000_000, compress_source=True, arm64_bcj=True
    )
    assert counts.total() == output.stat().st_size
    monkeypatch.setenv("PATH", "")
    restored = tools.parent / "installed"
    with ZipFile(output) as archive:
        assert archive.getinfo(small_native_pack.MODULE).compress_type == ZIP_DEFLATED
        native.unpack(archive, restored)
    for name, data in _files().items():
        assert (restored / name).read_bytes() == data


def test_only_source_deflates_and_the_physical_limit_includes_the_directory(inputs, apple):
    app, tools, plain = inputs
    output = tools.parent / "short.pyz"
    original = small_native_pack.pack(app, tools, plain, 10_000_000)
    report = small_native_pack.pack(app, tools, output, original.total(), compress_source=True)
    assert report.total() == output.stat().st_size < original.total()
    assert original.total() - report.total() == original["python"] - report["python"]
    with ZipFile(plain) as before, ZipFile(output) as after:
        assert before.namelist() == after.namelist()
        for item in after.infolist():
            body = before.read(item.filename)
            assert after.read(item) == body
            source = item.filename.endswith(".py") and body
            assert item.compress_type == (ZIP_DEFLATED if source else ZIP_STORED)
    info = subprocess.check_output([sys.executable, "-I", output, "info"], cwd=tools, text=True)
    assert f"python {report['python']}\n" in info
    assert info.endswith(f"total {report.total()}\n")
    frozen = output.read_bytes()
    with pytest.raises(ValueError, match="must be below"):
        small_native_pack.pack(app, tools, output, report.total(), compress_source=True)
    assert output.read_bytes() == frozen
    small_native_pack.pack(app, tools, output, report.total() + 1, compress_source=True)
    assert output.read_bytes() == frozen


@pytest.mark.parametrize(
    ("name", "codec"),
    [
        ("acoustic/en.py", ZIP_DEFLATED),
        ("recipes/COPYING", ZIP_LZMA),
        ("native/licenses/extra", ZIP_DEFLATED),
        ("experiments/asr/nested/file.py", ZIP_DEFLATED),
        ("experiments/asr/table.bin", ZIP_DEFLATED),
        ("experiments/asr/small_run.py", ZIP_LZMA),
    ],
)
def test_no_second_compression_of_assets_or_unsupported_source_formats(tmp_path, name, codec):
    app = tmp_path / "unsupported.pyz"
    with ZipFile(app, "w", codec) as archive:
        archive.writestr(name, b"content")
    with pytest.raises(ValueError, match="outer compression"):
        small_run.sizes(app)


@pytest.mark.parametrize("compress", [True, False])
@pytest.mark.parametrize("same", [True, False])
def test_identical_license_is_stored_once_and_both_installed_copies_are_exact(
    inputs, apple, monkeypatch, same, compress
):
    app, tools, output = inputs
    license_text = (tools / native.LICENSES[0]).read_bytes()
    monkeypatch.setattr(native, "KALDI_COPY", hashlib.sha256(license_text).hexdigest())
    with ZipFile(app, "a") as archive:
        archive.writestr(native.COPYING, license_text if same else b"another revision")
    report = small_native_pack.pack(app, tools, output, 10_000_000, compress_licenses=compress)
    assert report.total() == output.stat().st_size
    with ZipFile(output) as archive:
        assert ("native/" + native.LICENSES[0] not in archive.namelist()) == same
        for entry in archive.infolist():
            license_file = entry.filename in small_run.LICENSES
            assert entry.compress_type == (
                ZIP_DEFLATED if compress and license_file else ZIP_STORED
            )
        assert archive.read(native.COPYING) == (license_text if same else b"another revision")
        folder = tools.parent / "installed"
        native.unpack(archive, folder)
        assert (folder / native.LICENSES[0]).read_bytes() == license_text
        if same:
            monkeypatch.setattr(native, "KALDI_COPY", "other")
            with pytest.raises(ValueError, match="Incomplete"):
                native.unpack(archive, tools.parent / "wrong")


@pytest.mark.parametrize("change", ["permission", "alias", "library"])
def test_listen_checks_the_dispatcher_before_using_any_host_command(inputs, change):
    app, folder, _ = inputs
    work = folder.parent
    folder.rename(work / "native")
    tools = work / "native"
    (work / ".ready").write_text(small_run._key(app) + " en zh native assets=checked\n")
    native.check_commands(tools)
    if change == "permission":
        (tools / native.BIN).chmod(0o644)
    elif change == "alias":
        (tools / "bin/lattice-mbr-decode").unlink()
    else:
        (tools / native.LIB).unlink()
    with pytest.raises(ValueError, match="executable|lattice-mbr-decode|libfst"):
        small_run.listen(app, work, "en", [])


def test_native_feature_digest_binds_extractor_library_and_links(inputs):
    from experiments.asr import kaldi_independent as features

    _, tools, _ = inputs
    config = tools.parent / "mfcc.conf"
    config.write_text("--sample-frequency=16000\n")
    host = features._digest({}, config)
    initial = features._digest({}, config, native=tools)
    assert host != initial
    (tools / native.LIB).write_bytes(b"changed library")
    second = features._digest({}, config, native=tools)
    assert second != initial
    (tools / native.BIN).write_bytes(b"changed extractor")
    assert second != features._digest({}, config, native=tools)
    link = tools / "bin/compute-mfcc-feats"
    link.unlink()
    link.symlink_to("../other")
    with pytest.raises(ValueError, match="compute-mfcc-feats"):
        features._digest({}, config, native=tools)
