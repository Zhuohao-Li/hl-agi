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
