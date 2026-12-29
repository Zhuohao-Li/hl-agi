"""Offline leak checks using synthetic audio and metadata only."""

import wave
from hashlib import sha256

import pytest

from experiments.asr import kaldi_audit as audit
from experiments.asr import kaldi_groups


def test_true_corpus_ids():
    assert len(audit._AISHELL) == len(set(audit._AISHELL)) == 7176
    assert sha256("\n".join(audit._AISHELL).encode()).hexdigest() == audit._PATH_SHA256
    assert audit.identify("zh", "zh-0061") == ("BAC009S0764W0183", "S0764")
    assert audit.identify("zh", "zh-7175") == ("BAC009S0916W0495", "S0916")
    assert audit.identify("en", "459-138-0004") == ("459-138-0004", "459")
    for table in (kaldi_groups._HOLDOUT, kaldi_groups._FRESH):
        assert all(audit.identify("zh", key)[1] == speaker for key, speaker in table.items())


@pytest.mark.parametrize("key", ["zh-7176", "zh-1", "blind-zh-003-000003", "S0764"])
def test_no_synthetic_speakers(key):
    with pytest.raises(ValueError):
        audit.identify("zh", key)


def test_overlap_types_and_repeated_evaluation_samples(monkeypatch):
    monkeypatch.setattr(audit.sentences, "_pcm_digest", lambda path: path)
    first = audit.inventory("zh", [("pcm1", "zh-0000")])
    second = audit.inventory("zh", [("pcm2", "zh-0001")])
    same_id = audit.inventory("zh", [("pcm3", "BAC009S0764W0121")])
    same_pcm = audit.inventory("zh", [("pcm1", "zh-0370")])
    assert first.overlap(second) == (0, 0, 1)
    assert first.overlap(same_id) == (1, 0, 1)
    assert first.overlap(same_pcm) == (0, 1, 0)
    assert audit._combined({"first": first, "second": second}).counts() == (2, 2, 1)
    for repeated in (same_id, same_pcm):
        with pytest.raises(ValueError, match="Repeated evaluation"):
            audit._combined({"first": first, "later": repeated})


def test_real_export_takes_priority_over_source_cache(tmp_path):
    first = tmp_path / "first.wav"
    for name in ("first.wav", "other.wav"):
        with wave.open(str(tmp_path / name), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(b"\x01\x02")
    paths = {"1-1-1": first, "2-2-2": tmp_path / "other.wav"}
    (tmp_path / "id_map.tsv").write_text("u\t1-1-1\n")
    (tmp_path / "wav.scp").write_text(f"u {first}\n")
    (tmp_path / "utt2spk").write_text("u 1\n")
    real = audit.exported(tmp_path, "en", paths)
    assert real.counts() == (1, 1, 1)
    assert real.ids == {"1-1-1"}
    with pytest.raises(ValueError, match="Repeated recording"):
        audit.inventory("en", [(path, key) for key, path in paths.items()])
    (tmp_path / "feats.scp").write_text("other feature\n")
    with pytest.raises(ValueError, match="feature keys"):
        audit.exported(tmp_path, "en", paths)
    (tmp_path / "feats.scp").write_text("u feature\n")
    (tmp_path / "utt2spk").write_text("u 2\n")
    with pytest.raises(ValueError, match="speaker"):
        audit.exported(tmp_path, "en", paths)


def test_scale_cannot_introduce_evaluation_speaker(monkeypatch, tmp_path):
    monkeypatch.setattr(audit.sentences, "_pcm_digest", lambda path: path)
    monkeypatch.setattr(audit.kaldi_blind, "EARLIER", ())
    monkeypatch.setattr(audit.kaldi_blind, "records", lambda: [("a", "", "en", "3-1-1")])
    monkeypatch.setattr(audit.kaldi_validation, "records", lambda: [("b", "", "en", "4-1-1")])
    seed = [("x", "", "1", "1-1-1")]
    dev = [(f"d{i}", "", "2", f"2-1-{i}") for i in range(12)]
    extra = [("y", "", "3", "3-2-1")]
    monkeypatch.setattr(audit.libri_train, "records", lambda: seed + dev)
    monkeypatch.setattr(audit.libri_more, "records", lambda: extra)

    def exported(directory, lang, available):
        rows = dev if directory.name == "dev" else seed
        if "scale" in directory.relative_to(tmp_path).parts:
            rows = seed + extra
        return audit.inventory(lang, [(path, key) for path, _, _, key in rows])

    monkeypatch.setattr(audit, "exported", exported)
    assert audit.audit("en", tmp_path, scale=False)[2].counts() == (2, 2, 2)
    with pytest.raises(ValueError, match="scale overlaps evaluation"):
        audit.audit("en", tmp_path)
