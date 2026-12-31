"""Small synthetic checks for the fixed AISHELL-1 contour recipe."""

import numpy as np
import pytest

from experiments.asr import kaldi_f0
from experiments.asr import kaldi_f0_fit as fit


def rows():
    return np.array(
        [[1 + i, t, 0, t + 1 - 2 * i, t, 0, 0, 0, 0] for t in range(1, 6) for i in (0, 1)],
        dtype=float,
    )


def test_template_layout_and_shrinkage(tmp_path):
    for name in ("words.txt", "phones.txt", "L_disambig.fst"):
        (tmp_path / name).write_bytes(name.encode())
    body = fit.estimate(rows())
    assert body == fit.estimate(rows()) and len(body) == 2016
    asset = tmp_path / kaldi_f0.NAME
    asset.write_bytes(kaldi_f0.header(tmp_path) + body)
    mu, context, p = kaldi_f0.parameters(tmp_path, asset)
    assert asset.stat().st_size == 2116
    assert np.array_equal(mu[:, 0], np.arange(6))
    assert np.array_equal(mu[:, 1], np.arange(6))
    assert context[0, 1, 1, 0] == pytest.approx(1 / 101)
    assert context[0, 2, 2, 0] == pytest.approx(-1 / 101)
    assert not context[1].any()
    assert np.allclose(p, np.diag([1 / ((100 / 101) ** 2 + 0.005), *([200] * 5)]))


def test_reject_missing_or_invalid_tones():
    for bad in (rows()[:-2], rows()[:, :-1], np.zeros((0, 9))):
        with pytest.raises(ValueError):
            fit.estimate(bad)
    for column, value in ((0, -1), (2, 6), (1, 2.5), (3, np.nan)):
        bad = rows()
        bad[0, column] = value
        with pytest.raises(ValueError):
            fit.estimate(bad)


def test_draw_unique_prompts_and_duration_strata():
    groups = {"s": [(i, i, f"k{i}", str(i)) for i in range(6)]}
    used = {"2"}
    assert fit._draw(groups, ["s"], 1, used) == {"k0": "0", "k3": "3", "k4": "4"}
    with pytest.raises(ValueError, match="Incomplete"):
        fit._draw(groups, ["s"], 1, used)


def test_require_fixed_train_text(tmp_path):
    (tmp_path / "text").write_text("fake sample\n")
    with pytest.raises(ValueError, match="AISHELL train text"):
        fit.select(tmp_path)
