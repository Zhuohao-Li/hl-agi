import json
import wave
from hashlib import sha256

import pytest

from experiments.asr import confirmation, sentences


def test_fixed_confirmation_indices_do_not_overlap_initial_sample(monkeypatch):
    items = confirmation._manifest()
    assert items == [
        (lang, (4 * i + 1) * total // 200)
        for lang, total in (("zh", 7176), ("en", 2620))
        for i in range(50)
    ]
    assert len(set(items)) == 100
    assert set(items).isdisjoint(sentences._manifest())
    assert confirmation.CACHE != sentences.CACHE
    assert confirmation.CORPUS_SHA256 != sentences.CORPUS_SHA256
    monkeypatch.setattr(sentences, "_manifest", lambda: [items[0]])
    with pytest.raises(ValueError, match="overlap"):
        confirmation._manifest()


def test_independent_cache_and_hash(tmp_path, monkeypatch):
    pcm = b"\x01\x00"
    sample = ("en", 13)
    monkeypatch.setattr(confirmation, "CACHE", tmp_path / "confirmation")
    monkeypatch.setattr(sentences, "CACHE", tmp_path / "sentences")
    monkeypatch.setattr(confirmation, "_manifest", lambda: [sample])

    def fetch(work, item):
        assert item == sample
        with wave.open(str(work / "en-0013.wav"), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            f.writeframes(pcm)
        (work / "en-0013.json").write_text('{"text": "fixture", "id": "sample"}')

    monkeypatch.setattr(sentences, "_fetch", fetch)
    with pytest.raises(FileNotFoundError, match="asr.confirmation"):
        confirmation.records()
    with pytest.raises(ValueError, match="changed"):
        confirmation.prepare()
    assert not list(confirmation.CACHE.iterdir())
    expected = [(*sample, "sample", "fixture", sha256(pcm).hexdigest())]
    monkeypatch.setattr(
        confirmation, "CORPUS_SHA256", sha256(json.dumps(expected).encode()).hexdigest()
    )
    confirmation.prepare()
    monkeypatch.setattr(sentences, "_fetch", lambda *_: pytest.fail("unexpected download"))
    confirmation.prepare()
    path = confirmation.CACHE / "en-0013.wav"
    assert confirmation.records() == [(path, "fixture", "en", "sample")]
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="asr.confirmation"):
        confirmation.records()
    assert not sentences.CACHE.exists()
