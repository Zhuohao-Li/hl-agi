import hashlib

import pytest

from experiments.asr import kaldi_clean_eval as evaluate


def test_speaker_grouping_cannot_pool_recordings(tmp_path):
    (tmp_path / "utt2spk").write_text("a left\nb right\n")
    inverse = tmp_path / "spk2utt"
    inverse.write_text("left a\nright b\n")
    evaluate.check_speakers(tmp_path, 2)
    inverse.write_text("left a b\nright b\n")
    with pytest.raises(ValueError, match="unique speaker"):
        evaluate.check_speakers(tmp_path, 2)


def test_complete_independent_word_edits(tmp_path, monkeypatch):
    digest = hashlib.sha256(b"10-2-0001\n12-4-0000\n").hexdigest()
    monkeypatch.setitem(evaluate.kaldi_clean_dev.SPLITS, "tiny", (2, 3, digest))
    labels = hashlib.sha256(b"10-2-0001\tgood morning\n12-4-0000\thello\n").hexdigest()
    monkeypatch.setitem(evaluate.kaldi_clean_dev.LABELS, "tiny", labels)
    (tmp_path / "id_map.tsv").write_text("a 10-2-0001\nb 12-4-0000\n")
    refs = tmp_path / "text"
    refs.write_text("a good morning\nb hello\n")
    predicted = {"b": [], "a": ["good", "morning", "world"]}
    assert evaluate.score(tmp_path, "tiny", predicted) == [
        ("tiny", "10-2-0001", 2, 3, 1),
        ("tiny", "12-4-0000", 1, 0, 1),
    ]
    with pytest.raises(ValueError, match="Incomplete"):
        evaluate.score(tmp_path, "tiny", {"a": predicted["a"]})
    refs.write_text("a morning\nb hello\n")
    with pytest.raises(ValueError, match="word count"):
        evaluate.score(tmp_path, "tiny", predicted)
    for changed in ("a good evening\nb hello\n", "a hello\nb good morning\n"):
        refs.write_text(changed)
        with pytest.raises(ValueError, match="reference text"):
            evaluate.score(tmp_path, "tiny", predicted)
    refs.write_text("b hello\na good morning\n")
    (tmp_path / "id_map.tsv").write_text("a 10-2-0001 extra\nb 12-4-0000\n")
    with pytest.raises(ValueError, match="Incomplete"):
        evaluate.score(tmp_path, "tiny", predicted)


@pytest.mark.parametrize("per_wav", [False, True])
def test_development_result_records_independent_wav_features(tmp_path, monkeypatch, per_wav):
    import sys

    monkeypatch.setattr(evaluate, "check_speakers", lambda *args: None)

    def recognize(*args, **opts):
        assert opts["per_wav"] is per_wav
        return {"a": ["word"]}

    monkeypatch.setattr(evaluate.small_eval, "_search", recognize)
    monkeypatch.setattr(evaluate, "score", lambda *args: [("probe", "1-1-0001", 1, 1, 0)])
    out = tmp_path / "result.csv"
    cmd = ["eval", ".", ".", "probe", "trial", "--output", str(out)]
    monkeypatch.setattr(sys, "argv", cmd + (["--per-wav"] if per_wav else []))
    evaluate.main()
    assert out.read_text().splitlines() == [
        "split,id,reference,recognized,errors" + (",features" if per_wav else ""),
        "probe,1-1-0001,1,1,0" + (",per-wav" if per_wav else ""),
    ]
