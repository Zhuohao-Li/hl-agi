"""Source-only packaging and isolated CLI startup. No decoder or data access."""

import os
import subprocess
import sys
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from experiments.asr import kaldi_pack as pack


def test_reproducible_unmodified_source_only():
    data = pack.archive()
    assert data == pack.archive() and len(data) < 45_000
    assert set(pack.MODULES).isdisjoint(
        {"aishell_train", "arpa", "kaldi_data", "kaldi_lexicon", "kaldi_lm", "kaldi_paired"}
    )
    with ZipFile(BytesIO(data)) as app:
        assert app.namelist() == ["__main__.py", "source.zip"]
        assert app.read("__main__.py") == pack.MAIN
        assert all(item.compress_type == ZIP_DEFLATED for item in app.infolist())
        with ZipFile(BytesIO(app.read("source.zip"))) as src:
            expected = {"experiments/__init__.py": b"", "experiments/asr/__init__.py": b""}
            for name in pack.MODULES:
                expected[f"experiments/asr/{name}.py"] = (pack.SOURCE / f"{name}.py").read_bytes()
            assert src.namelist() == sorted(expected)
            assert all(item.compress_type == ZIP_STORED for item in src.infolist())
            assert all(src.read(name) == content for name, content in expected.items())


def _launch(tmp_path, *args):
    app = tmp_path / "test app.pyz"
    app.write_bytes(pack.archive())
    cwd = tmp_path / "another directory"
    cwd.mkdir(exist_ok=True)
    output = subprocess.check_output(
        [sys.executable, "-I", "-B", app, *args],
        cwd=cwd,
        env={**os.environ, "TMPDIR": str(cwd)},
        text=True,
    )
    assert not list(cwd.iterdir())
    return output


def test_isolated_help_without_models(tmp_path):
    default = _launch(tmp_path, "--help")
    assert "--lm" in default and "fourgram" in default
    assert _launch(tmp_path, "listen", "--help") == default
    causal = _launch(tmp_path, "causal", "--help")
    assert "--history" in causal and "--fourgram" in causal


def test_external_cache_resolution_without_recognition(tmp_path, monkeypatch):
    # Replace just the entry point with a probe of the real modules' paths.
    source = tmp_path / "source"
    source.mkdir()
    for name in pack.MODULES:
        (source / f"{name}.py").write_bytes((pack.SOURCE / f"{name}.py").read_bytes())
    (source / "kaldi_listen.py").write_text(
        "from .kaldi_setup import BASE\nfrom .kaldi_charlm import DIRECTORY\n"
        "def main():\n    print(BASE.resolve())\n    print(DIRECTORY.resolve())\n"
    )
    monkeypatch.setattr(pack, "SOURCE", source)
    cache = tmp_path / "external cache"
    cache.mkdir()
    paths = _launch(tmp_path, "--base", cache / "kaldi").splitlines()
    assert paths == [str(cache / "kaldi"), str(cache / "asr/kaldi_charlm")]
    assert not list(cache.iterdir())
