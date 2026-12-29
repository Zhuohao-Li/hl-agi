import sys

import pytest

from experiments.asr import kaldi_compare as kc


def test_one_missing_output_cannot_remove_utterance():
    assert kc.combine({"a": ["no"]}, {"b": ["go"]}, {"a": ["no"], "b": ["go"]}) == {
        "a": ["no"],
        "b": ["go"],
    }


def test_dev_search_cannot_use_test_splits(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["kaldi_compare", "fresh", "--sweep"])
    with pytest.raises(SystemExit) as error:
        kc.main()
    assert error.value.code == 2


@pytest.mark.parametrize(
    ("lang", "other", "main"), [("zh", "words", "words"), ("en", "vox", "books")]
)
def test_frozen_votes_and_no_scores_needed(tmp_path, lang, other, main, monkeypatch):
    def mock(root, language, split, lm, params):
        assert root == tmp_path and language == lang and split == "fresh_spk"
        return {"u": [lm, str(params)]}

    monkeypatch.setattr(kc, "predict", mock)
    systems = kc.recognize(tmp_path, lang, "fresh_spk")
    assert systems["tuned"]["u"][0] == main
    assert other in systems
    assert systems["direct_vote"]["u"][0] == "direct"
    assert systems["vote"]["u"][0] == main
    assert systems["direct"]["u"][1] == "(12, 0, 0)"


@pytest.mark.parametrize(
    ("split", "solo", "expected"),
    [("check", False, "check"), ("fresh", True, "fresh"), ("holdout", False, "holdout_spk")],
)
def test_split_protocol_and_primary_method(tmp_path, monkeypatch, split, solo, expected):
    def recognize(root, lang, part, **kwargs):
        assert part == expected
        return {"sat": {"u": []}}

    monkeypatch.setattr(kc, "recognize", recognize)
    for lang, module in (("zh", kc.kaldi_context), ("en", kc.kaldi_fusion)):
        directory = tmp_path / lang / "data" / expected
        directory.mkdir(parents=True)
        (directory / "text").write_text("u a\n")
        (directory / "id_map.tsv").write_text("u original\n")
        monkeypatch.setattr(module, "predict", lambda r, p: {"u": ["a"]})
    rows = list(kc.evaluate(tmp_path, split, isolated=solo))
    assert len(rows) == 2 and all(row["hl"] == 0 and row["sat"] == 1 for row in rows)
