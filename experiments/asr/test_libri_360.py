import hashlib
import wave

import pytest

from experiments.asr import libri_360 as libri


def test_pinned_training_shards(tmp_path):
    sums = libri.checksums()
    assert len(sums) == 48 and "train.360" in libri.SOURCE
    assert all(len(checksum) == 64 for checksum in sums.values())
    (tmp_path / "0000.parquet").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="Wrong training shard"):
        libri.convert(tmp_path, tmp_path / "out", 0)
    assert not (tmp_path / "out").exists()


def test_check_key_speaker_and_text():
    assert libri._check_row("123-289-0000", 123, 289, "IT'S BLUE") == "it's blue"
    for key in ("../123-289-0000", "125-289-0000", "123-286-0000", "123-289-1"):
        with pytest.raises(ValueError):
            libri._check_row(key, 123, 289, "hi")
    with pytest.raises(ValueError, match="speaker"):
        libri._check_row("460-289-0000", 460, 289, "held")
    with pytest.raises(ValueError, match="Empty"):
        libri._check_row("123-289-0000", 123, 289, "...")


def test_duplicate_or_changed_samples_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(libri, "SHARDS", 2)
    samples = bytes(range(80))
    digest = hashlib.sha256(samples).hexdigest()
    for i in range(2):
        shard = tmp_path / f"{i:04}"
        key = f"15-412-{i:04}"
        shard.mkdir()
        with wave.open(str(shard / f"{key}.wav"), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(samples)
        (shard / "manifest.tsv").write_text(f"{key}\t{digest}\t40\tgood day\n")
    rows = libri.records(tmp_path)
    assert next(rows)[1:] == ("good day", "15", "15-412-0000")
    with pytest.raises(ValueError, match="Duplicate"):
        next(rows)
    path = tmp_path / "0000/15-412-0000.wav"
    path.write_bytes(path.read_bytes()[:-2] + b"ab")
    with pytest.raises(ValueError, match="Mismatched"):
        list(libri.records(tmp_path))
