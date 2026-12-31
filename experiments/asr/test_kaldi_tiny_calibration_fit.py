"""Tiny training equations on synthetic alternatives only."""

import numpy as np
import pytest

from experiments.asr import kaldi_tiny_calibration_fit as fit


def test_edit_residual_is_centered_and_invariant_to_cost_offsets():
    paths = [((1,), 0.0, 0.0), ((2,), 0.0, 0.0)]
    for offset in (0.0, 1_000_000.0):

        def features(ids, graph, acoustic, offset=offset):
            return [offset, -1 if ids == (1,) else 1, *([0.0] * 7)]

        gram, rhs = fit._system(paths, (1,), features)
        # Equiprobable one-word hypotheses have the same expected distance.
        # The lower-cost update must favor the correct one.
        assert gram.shape == (9, 9)
        assert gram[0, 0] == pytest.approx(1.0)
        assert np.count_nonzero(gram) == 1
        assert rhs == pytest.approx([0.5, *([0.0] * 8)])


def test_sentence_level_risk_is_a_nuisance_term_only():
    gram = np.eye(9) * 100
    rhs = np.zeros(9)
    expected = fit._solve(gram, rhs)
    rhs[-1] = 123
    assert len(expected) == 8 and fit._solve(gram, rhs) == expected
    with pytest.raises(ValueError, match="competing"):
        fit._solve(np.zeros_like(gram), rhs)


def test_unmatched_and_uninformative_active_candidates_are_rejected():
    refs = {"a": ["example"]}
    with pytest.raises(ValueError, match="Unmatched"):
        fit._estimate({}, refs, {"a": True}, {}, None)
    with pytest.raises(ValueError, match="Empty"):
        fit._estimate({"a": []}, refs, {"a": True}, {}, None)
    with pytest.raises(ValueError, match="competing"):
        fit._estimate({"a": []}, refs, {"a": False}, {}, None)


def test_only_the_short_training_partition_and_held_out_acoustic_tree(tmp_path, monkeypatch):
    base = tmp_path / "model"
    tree = base / fit.small_eval.PRIMARY["en"] / "exp/sat/tree"
    tree.parent.mkdir(parents=True)
    tree.write_bytes(b"460h")
    with pytest.raises(ValueError, match="100h"):
        fit._inputs(base, tmp_path)
    monkeypatch.setattr(fit.kaldi_margin_fit, "TREE100", fit.small_eval._digest(tree))
    data = tmp_path / "data/brief"
    data.mkdir(parents=True)
    (data / "text").touch()
    with pytest.raises(ValueError, match="references"):
        fit._inputs(base, tmp_path)
    monkeypatch.setattr(fit.kaldi_margin_fit, "_source", lambda _: (data, "loo"))
    with pytest.raises(ValueError, match="brief"):
        fit._inputs(base, tmp_path)
