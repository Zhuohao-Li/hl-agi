import json
import wave
from hashlib import sha256
from pathlib import Path

import pytest

from experiments.asr import confirmation, fresh, holdout, sentences


def test_predefined_indices_do_not_reuse_prior_rows():
    assert fresh._manifest() == [
        (lang, (4 * i + 3) * total // 400)
        for lang, total in (("zh", 7176), ("en", 2620))
        for i in range(100)
    ]
    splits = (sentences, confirmation, holdout, fresh)
    assert len({row for split in splits for row in split._manifest()}) == 540
    assert len({split.CACHE for split in splits}) == 4
    assert len({split.CORPUS_SHA256 for split in splits}) == 4
    assert len(list(holdout._pages(fresh._manifest()))) == 75


@pytest.mark.parametrize("earlier", [sentences, confirmation, holdout])
def test_reject_prior_rows(monkeypatch, earlier):
    item = fresh._manifest()[0]
    monkeypatch.setattr(earlier, "_manifest", lambda: [item])
    with pytest.raises(ValueError, match="overlap"):
        fresh._manifest()


def test_fresh_cache_has_its_own_integrity_check(monkeypatch, tmp_path):
    monkeypatch.setattr(fresh, "CACHE", tmp_path)
    monkeypatch.setattr(fresh, "_manifest", lambda: [("en", 19)])
    pcm = b"\x01\x00"

    def fetch(work, items):
        assert items == [("en", 19)]
        with wave.open(str(work / "en-0019.wav"), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        (work / "en-0019.json").write_text('{"id":"key","text":"fixture"}')

    monkeypatch.setattr(holdout, "_download", fetch)
    with pytest.raises(FileNotFoundError, match="asr.fresh"):
        fresh.records()
    with pytest.raises(ValueError, match="changed"):
        fresh.prepare()
    assert not list(tmp_path.iterdir())
    expected = [("en", 19, "key", "fixture", sha256(pcm).hexdigest())]
    monkeypatch.setattr(fresh, "CORPUS_SHA256", sha256(json.dumps(expected).encode()).hexdigest())
    fresh.prepare()
    monkeypatch.setattr(holdout, "_download", lambda *_: pytest.fail("unexpected download"))
    fresh.prepare()
    assert fresh.records() == [(tmp_path / "en-0019.wav", "fixture", "en", "key")]
    (tmp_path / "en-0019.json").write_text('{"id":"key","text":"changed"}')
    with pytest.raises(ValueError, match="asr.fresh"):
        fresh.records()


def test_audit_id_and_audio(monkeypatch):
    monkeypatch.setattr(sentences, "records", lambda: [(Path("a"), "", "en", "one")])
    monkeypatch.setattr(confirmation, "records", lambda: [(Path("b"), "", "zh", "two")])
    monkeypatch.setattr(holdout, "records", lambda: [(Path("c"), "", "en", "three")])
    monkeypatch.setattr(fresh, "records", lambda: [(Path("d"), "", "zh", "four")])
    monkeypatch.setattr(sentences, "_pcm_digest", lambda path: path.name)
    fresh.verify_disjoint()
    monkeypatch.setattr(fresh, "records", lambda: [(Path("d"), "", "en", "three")])
    with pytest.raises(ValueError, match="sample ID"):
        fresh.verify_disjoint()
    monkeypatch.setattr(fresh, "records", lambda: [(Path("a"), "", "en", "four")])
    with pytest.raises(ValueError, match="audio"):
        fresh.verify_disjoint()
