from types import SimpleNamespace

import pytest

from experiments.asr import kaldi_paired, kaldi_scaled


def data(root):
    root.mkdir(parents=True)
    (root / "text").write_text("a 今 天\nb 下 雨\n")
    (root / "id_map.tsv").write_text("a first\nb second\n")
    return root


def test_all_four_cells_use_same_references_even_for_empty_hypotheses(tmp_path, monkeypatch):
    data(tmp_path / "zh/data/check")
    visits = []

    def subject(root, split, lang):
        visits.append((root, split, lang))
        return {"a": ["今", "天"]}

    monkeypatch.setattr(kaldi_paired, "original", lambda *_: {"b": ["下", "雪"]})
    policy = SimpleNamespace(SYSTEM={"zh": "scale"}, predict=subject)
    first, second = kaldi_paired.evaluate(tmp_path, "zh", "check", policy)
    assert visits == [(tmp_path / name, "check", "zh") for name in ("zh", "scale/zh")]
    assert first["reference"] == second["reference"] == 2
    assert first["seed"] == first["expanded"] == second["expanded_rule"] == 2
    assert first["expanded_rule"] == first["seed_rule"] == 0
    assert second["expanded"] == second["seed"] == 1


def test_no_duplicate_columns_or_training_split(tmp_path):
    with pytest.raises(ValueError, match="Duplicate method"):
        list(kaldi_paired.paired(data(tmp_path / "data"), [("A", {})] * 2, "zh", "check"))
    with pytest.raises(ValueError, match="evaluation split"):
        kaldi_paired.evaluate(tmp_path, "zh", "train", kaldi_scaled)
    with pytest.raises(ValueError, match="en or zh"):
        kaldi_scaled.predict(tmp_path, "dev", "other")
