import wave
from collections import Counter

import pytest

from experiments.asr import mswc


def _rows():
    rows = []
    for split in ("TRAIN", "DEV", "TEST"):
        for word in "甲乙丙丁戊己庚辛壬癸":
            for i in range(13):
                key = f"{word}-{split}-{i}"
                rows.append(
                    {
                        "SET": split,
                        "LINK": f"{word}/{key}.opus",
                        "WORD": word,
                        "VALID": str(i != 0),
                        "SPEAKER": "shared" if i == 1 else key,
                    }
                )
    return rows


def test_speaker_disjoint_selection_preserves_official_partitions():
    rows = _rows()
    selected = mswc._select(rows)
    assert len(selected) == len({row[2] for row in selected.values()}) == 250
    assert len({row[0] for row in selected.values()}) == 250
    for source, split, limit in mswc.SPLITS:
        subset = [(link, r[1]) for link, r in selected.items() if r[3] == split]
        assert all(source in link and not link.endswith("-0.opus") for link, _ in subset)
        assert Counter(word for _, word in subset) == dict.fromkeys("甲乙丙丁戊己庚辛壬癸", limit)
    with pytest.raises(ValueError, match="Insufficient"):
        mswc._select([dict(row, SPEAKER="same") for row in rows])


def test_archive_rejected_before_parsing(tmp_path, monkeypatch):
    monkeypatch.setattr(mswc, "CACHE", tmp_path)
    (tmp_path / "splits.tar.gz").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="SHA-256"):
        mswc.records()


def test_offline_cache_and_pcm_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(mswc, "CACHE", tmp_path)
    path = tmp_path / "source.wav"
    row = (path, "日本", "speaker", "enroll")
    monkeypatch.setattr(mswc, "_manifest", lambda: {"source.opus": row})
    with pytest.raises(FileNotFoundError, match="experiments.asr.mswc"):
        mswc.records()
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(32_000))
    (tmp_path / "pcm.sha256").write_text(mswc._digest([row]))
    mswc.prepare()
    assert mswc.records() == [row]
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    with pytest.raises(ValueError, match="PCM changed"):
        mswc.records()
