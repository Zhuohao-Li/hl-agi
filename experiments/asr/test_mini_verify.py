"""The measured artifact must contain exactly the readable mini sources."""

import hashlib
from zipfile import ZipFile

import pytest

from experiments.asr import mini_verify


def test_bundle_contents_and_counts(tmp_path):
    app = tmp_path / "mini.pyz"
    stats = mini_verify.package(app)
    with ZipFile(app) as archive:
        assert archive.namelist() == ["__main__.py", "english.py", "search.py"]
        sources = [archive.read(name) for name in archive.namelist()]
        assert all(
            src == (mini_verify.SOURCE / name).read_bytes()
            for name, src in zip(archive.namelist(), sources, strict=True)
        )
    assert stats["lines"] == sum(len(s.splitlines()) for s in sources)
    assert stats["source_bytes"] == sum(map(len, sources))
    assert stats["zip_bytes"] == len(app.read_bytes())
    assert stats["zip_sha256"] == hashlib.sha256(app.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        mini_verify.package(app)
    assert mini_verify.package(tmp_path / "second.pyz") == stats
