from collections import Counter
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest

from experiments.asr import fsdd


def test_official_split_and_balanced_subset(monkeypatch):
    monkeypatch.setattr(fsdd, "records", fsdd._manifest)
    train, test = fsdd.split()
    few, same_test = fsdd.split(2)
    assert same_test == test
    assert set(train).isdisjoint(test)
    assert few == train[:120]
    for rows, indices in ((train, range(5, 50)), (test, range(5)), (few, range(5, 7))):
        assert Counter(i for _, _, _, i in rows) == {i: 60 for i in indices}
        assert len({path for path, *_ in rows}) == len(rows)
        assert len({(digit, speaker) for _, digit, speaker, _ in rows}) == 60
        for path, digit, speaker, index in rows:
            assert path.name == f"{digit}_{speaker}_{index}.wav"
    for invalid in (0, 46):
        with pytest.raises(ValueError, match="shots"):
            fsdd.split(invalid)


def test_verify_before_extract_and_detect_cache_changes(tmp_path, monkeypatch):
    path = tmp_path / "7_jackson_5.wav"
    rows = [(path, "7", "jackson", 5)]
    monkeypatch.setattr(fsdd, "CACHE", tmp_path)
    monkeypatch.setattr(fsdd, "_manifest", lambda: rows)
    sample = b"test fixture"
    content = BytesIO()
    with ZipFile(content, "w") as zip_file:
        zip_file.writestr(
            f"free-spoken-digit-dataset-{fsdd.REVISION}/recordings/{path.name}", sample
        )
        zip_file.writestr("other.py", "do not extract")
    payload = content.getvalue()
    monkeypatch.setattr(fsdd, "urlopen", lambda url, timeout: BytesIO(payload))
    with pytest.raises(ValueError, match="archive SHA-256"):
        fsdd.prepare()
    assert not path.exists()

    monkeypatch.setattr(fsdd, "ARCHIVE_SHA256", sha256(payload).hexdigest())
    digest = sha256(path.name.encode() + b"\0" + sha256(sample).digest()).hexdigest()
    monkeypatch.setattr(fsdd, "WAV_SHA256", digest)
    fsdd.prepare()
    assert list(tmp_path.iterdir()) == [path]
    monkeypatch.setattr(fsdd, "urlopen", lambda *a, **kw: pytest.fail("expected cache hit"))
    fsdd.prepare()
    assert fsdd.records() == rows
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="recordings changed"):
        fsdd.records()
