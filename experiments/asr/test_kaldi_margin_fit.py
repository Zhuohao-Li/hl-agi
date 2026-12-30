"""The fitting path must not mix readers, change ties into labels or drop fallbacks."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.asr import kaldi_margin as rank
from experiments.asr import kaldi_margin_fit as fit


def _pairs():
    for gap in (0, 1):
        x = np.zeros(rank.WIDTH)
        x[gap] = 1
        yield gap, x, 1, 0.9, 0.0
        yield gap, -x, 0, 0.8, 0.0


def test_two_small_corrections_are_independent():
    pairs = list(_pairs())
    data = fit.fit(pairs)
    assert len(data) == 212
    weights = rank.decode(data)
    assert weights[0, 0] > 0 and weights[1, 1] > 0
    assert np.count_nonzero(weights) == 2
    assert data == fit.fit(pairs[::-1])
    with pytest.raises(ValueError, match="informative"):
        fit.fit(pairs[2:])


def test_examples_drop_tied_edits_and_measure_total_word_distance():
    bins = [[(1, 0.6), (2, 0.3), (3, 0.1)], [(0, 0.65), (4, 0.35)]]

    def candidates(_bins):
        assert _bins is bins
        yield 0, 2, 0, "substitution", 0.1
        yield 0, 3, 0, "tie", 0.2
        yield 1, 4, 1, "gap", 0.3

    rows = list(fit.examples(SimpleNamespace(pairs=candidates), bins, [2]))
    assert rows == [(0, "substitution", 1, pytest.approx(0.9), 0.1), (1, "gap", 0, 1.0, 0.3)]
    assert bins[0][0] == (1, 0.6)


def test_folds_are_reader_disjoint_and_keep_fallback_errors(capsys):
    keys = [f"{i}-7-0001" for i in range(40)]
    assert len({fit._fold(k) for k in keys}) == 5
    items = [(k, [2], [1], None, list(_pairs())) for k in keys]
    engine = SimpleNamespace(grammar=None, lex=None)
    data = fit.cross_validate(engine, items)
    assert data == fit.fit(list(_pairs()) * len(items))
    for row in capsys.readouterr().out.splitlines():
        fields = row.split()
        assert fields[3] == fields[5] == fields[7] == fields[9]
    for k in keys:
        assert fit._fold(k) == fit._fold(k.split("-")[0] + "-8-0002")
    with pytest.raises(ValueError, match="Repeated"):
        fit.cross_validate(engine, items + items[:1])


def test_only_training_inputs_without_reference_files_can_be_searched(tmp_path):
    with pytest.raises(ValueError, match="single rank training"):
        fit._source(tmp_path)
    split = tmp_path / "data" / "brief"
    split.mkdir(parents=True)
    (split / "text").touch()
    with pytest.raises(ValueError, match="references out"):
        fit._source(tmp_path)
    (tmp_path / "data" / "loo").mkdir()
    with pytest.raises(ValueError, match="single rank training"):
        fit._source(tmp_path)


def test_search_must_use_the_disjoint_acoustic_recipe(tmp_path, monkeypatch):
    model = tmp_path / fit.small_eval.PRIMARY["en"]
    sat = model / "exp/sat"
    sat.mkdir(parents=True)
    tree = sat / "tree"
    tree.write_bytes(b"held-out")
    monkeypatch.setattr(fit, "TREE100", fit.small_eval._digest(tree))
    lm = model / "data/lang_fourgram"
    lm.mkdir(parents=True)
    (lm / "syntax.bin").touch()
    assert fit._teacher(tmp_path) == model
    (lm / "margin.bin").touch()
    with pytest.raises(ValueError, match="without margin"):
        fit._teacher(tmp_path)
    tree.write_bytes(b"includes the calibration readers")
    with pytest.raises(ValueError, match="100h"):
        fit._teacher(tmp_path)
