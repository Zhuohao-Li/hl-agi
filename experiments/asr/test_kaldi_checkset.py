"""Check sampling and isolation offline. No recorded speech or predictions are needed."""

import json
import wave
from hashlib import sha256
from pathlib import Path

import pytest

from experiments.asr import kaldi_checkset as check


def test_fixed_confirmation_manifest_and_disjoint_indices():
    items = check._manifest()
    previous = {row for split in check.EARLIER for row in split._manifest()}
    assert len(previous) == 540
    assert len(set(items)) == 80
    assert previous.isdisjoint(items)
    assert items == [
        (lang, (8 * i + 1) * total // 320)
        for lang, total in (("zh", 7176), ("en", 2620))
        for i in range(40)
    ]
    assert sha256(json.dumps(items).encode()).hexdigest() == (
        "8da3078625adc3f6a4b37dff7bdb55f9ba92046f9cbb20e2c176844f5861e7df"
    )


def test_collisions_advance_without_changing_other_bins(monkeypatch):
    original = check._manifest()
    lang, index = original[0]
    monkeypatch.setattr(check, "EARLIER", (check.sentences,))
    monkeypatch.setattr(check.sentences, "_manifest", lambda: [(lang, index), (lang, index + 1)])
    assert check._manifest() == [(lang, index + 2), *original[1:]]


def test_cache_validates_audio_and_labels(monkeypatch, tmp_path):
    monkeypatch.setattr(check, "CACHE", tmp_path)
    monkeypatch.setattr(check, "_manifest", lambda: [("en", 11)])
    pcm = b"\x01\x00"
    fingerprints = [("en", 11, "original", "text", sha256(pcm).hexdigest())]
    monkeypatch.setattr(
        check, "CORPUS_SHA256", sha256(json.dumps(fingerprints).encode()).hexdigest()
    )

    def fetch(directory, items):
        assert items == [("en", 11)]
        with wave.open(str(directory / "en-0011.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(pcm)
        (directory / "en-0011.json").write_text('{"id":"original","text":"text"}')

    monkeypatch.setattr(check.holdout, "_download", fetch)
    check.prepare()
    monkeypatch.setattr(check.holdout, "_download", lambda *_: pytest.fail("unexpected network"))
    check.prepare()
    assert check.records() == [(tmp_path / "en-0011.wav", "text", "en", "original")]
    (tmp_path / "en-0011.json").write_text('{"id":"original","text":"changed"}')
    with pytest.raises(ValueError, match="kaldi_checkset"):
        check.records()


@pytest.mark.parametrize("other", (*check.EARLIER, check.aishell_train, check.libri_train))
def test_overlap_detection_by_id_or_pcm(monkeypatch, other):
    monkeypatch.setattr(check, "records", lambda: [(Path("one.wav"), "a", "en", "a")])
    monkeypatch.setattr(check.sentences, "_pcm_digest", lambda p: p.name)
    for split in (*check.EARLIER, check.aishell_train, check.libri_train):
        monkeypatch.setattr(split, "records", list)
    assert check.verify_disjoint() == check.records()
    monkeypatch.setattr(other, "records", lambda: [(Path("two.wav"), "b", "speaker", "a")])
    with pytest.raises(ValueError, match="sample ID"):
        check.verify_disjoint()
    monkeypatch.setattr(other, "records", lambda: [(Path("one.wav"), "b", "speaker", "b")])
    with pytest.raises(ValueError, match="PCM"):
        check.verify_disjoint()


def test_export_does_not_pool_recordings_of_one_speaker(monkeypatch, tmp_path):
    monkeypatch.setattr(
        check,
        "verify_disjoint",
        lambda: [
            (tmp_path / "a.wav", "甲", "zh", "zh-0001"),
            (tmp_path / "b.wav", "乙", "zh", "zh-0002"),
            (tmp_path / "c.wav", "Hi", "en", "12-1-0001"),
            (tmp_path / "d.wav", "Hi", "en", "12-1-0002"),
        ],
    )
    check.export(tmp_path)
    for lang in ("zh", "en"):
        directory = tmp_path / lang / "data/check"
        groups = (directory / "spk2utt").read_text().splitlines()
        assert len(groups) == 2
        assert all(len(group.split()) == 2 for group in groups)
