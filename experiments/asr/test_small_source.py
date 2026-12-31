"""Synthetic source archives only. No recognizer or external speech tools needed."""

import io
import lzma
import os
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from experiments.asr import small_assets, small_eval, small_run
from experiments.asr import small_source as source
from experiments.asr import small_source_pack as packer


def _files():
    files = source.STUBS.copy()
    for module in ("small_run", "small_assets", "kaldi_setup"):
        files[f"experiments/asr/{module}.py"] = (packer.HERE / f"{module}.py").read_bytes()
    return files


def _write(app, files):
    with ZipFile(app, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data, ZIP_DEFLATED if small_run.is_source(name) else 0)


def _marker(work, app):
    key = small_run._key(app)
    flags = [key, "en"]
    digest, _ = small_assets.inspect(work, flags)
    (work / ".ready").write_text(" ".join([*flags, digest]))
    return key


@pytest.mark.parametrize("native", [False, True])
def test_isolated_source_archive(tmp_path, native):
    files = _files()
    assets = {"recipes/COPYING": b"License text", "acoustic/en.sat": b"compressed model"}
    if native:
        files["experiments/asr/small_native.py"] = (packer.HERE / "small_native.py").read_bytes()
        assets["native/licenses/NOTICES"] = b"Notice"
        assets["native/bin/hl-kaldi.xz"] = b"unchanged"
    base, app = tmp_path / "base.pyz", tmp_path / "out.pyz"
    _write(base, files | assets)
    counts = packer.pack(base, app, small_run.LIMIT)
    assert counts.total() == app.stat().st_size
    with ZipFile(app) as z:
        assert packer.verify(z) == files
        assert counts["python"] == sum(
            z.getinfo(p).compress_size for p in [*source.STUBS, source.BLOCK]
        )
        assert all(z.read(name) == data for name, data in assets.items())
        with ZipFile(io.BytesIO(lzma.decompress(z.read(source.BLOCK)))) as inner:
            assert {p: inner.read(p) for p in inner.namelist()} == files
    scratch = tmp_path / "isolated"
    scratch.mkdir()
    (tmp_path / "experiments.py").write_text("raise RuntimeError('host module')")
    env = dict(os.environ, TMPDIR=str(scratch), PYTHONPATH=str(tmp_path))
    cmd = [sys.executable, "-I", str(app)]
    out = subprocess.check_output([*cmd, "info"], cwd=tmp_path, env=env, text=True)
    assert f"total {counts.total()}" in out
    key = _marker(tmp_path, app)
    out = subprocess.check_output([*cmd, "verify", "."], cwd=tmp_path, env=env, text=True)
    assert f"package_sha256 {key}" in out
    assert not list(scratch.iterdir())
    before = app.read_bytes()
    with pytest.raises(ValueError, match="must be below"):
        packer.pack(base, app, counts.total())
    assert app.read_bytes() == before
    with pytest.raises(ValueError, match="already packed"):
        packer.pack(app, base, small_run.LIMIT)


def test_release_still_checks_source_and_cache(tmp_path):
    base, app = tmp_path / "input.pyz", tmp_path / "app.pyz"
    root = tmp_path / "kaldi"
    root.mkdir()
    _write(base, _files())
    packer.pack(base, app, small_run.LIMIT)
    _marker(tmp_path, app)
    assert "cache_sha256" in small_eval._release(app, root, "en", False, False)[1]
    (root / "extra").write_bytes(b"altered")
    with pytest.raises(ValueError, match="changed"):
        small_eval._release(app, root, "en", False, False)
    with ZipFile(app) as z:
        outer = {p: z.read(p) for p in z.namelist()}
    files = _files()
    files["experiments/asr/kaldi_setup.py"] += b"\nraise AssertionError()"
    for name, data in (
        (source.INIT, b"raise AssertionError()"),
        (source.BLOCK, packer._block(files)),
    ):
        _write(app, outer | {name: data})
        _marker(tmp_path, app)
        with pytest.raises(ValueError, match="Different"):
            small_eval._release(app, root, "en", False, False)


def test_reject_ambiguous_or_unsafe_source(tmp_path):
    files = _files()
    app = tmp_path / "bad.pyz"
    checked = packer._block(files)
    for block in (
        checked + b"more",
        checked[:-1],
        lzma.compress(bytes(source.LIMIT + 1), preset=0),
        packer._block(files | {"experiments/asr/../escape.py": b"ignored"}),
        packer._block(files | {"experiments/asr/kaldi_setup.pyc": b"shadow"}),
        packer._block({p: b"edited" if p == "__main__.py" else b for p, b in files.items()}),
        packer._block({p: b for p, b in files.items() if not p.endswith("small_assets.py")}),
    ):
        _write(app, source.STUBS | {source.BLOCK: block})
        with ZipFile(app) as z, pytest.raises(ValueError):
            source.read(z)
    with ZipFile(app, "a") as z, pytest.warns(UserWarning, match="Duplicate"):
        z.writestr(source.BLOCK, checked)
    with ZipFile(app) as z, pytest.raises(ValueError, match="duplicate"):
        source.read(z)
