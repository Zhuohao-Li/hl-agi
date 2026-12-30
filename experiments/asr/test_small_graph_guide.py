"""No external lexicon or Kaldi installation required."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.asr import small_bundle, small_graph_compact


def test_guide_respects_explicit_endings_and_word_ids():
    prior = SimpleNamespace(
        rank=np.array([0, 1, 0, 1, 0, 0]),
        unigram=np.array([0, -2, -2, -4, 0, 0]),
        group=np.array([0, 1, 1, 2, 0, 0]),
        pair=np.asarray([[0], [0.5], [-1]]),
    )
    # Only words 1 and 3 start histories. The first second-order state is BOS.
    root = (
        None,
        None,
        np.array([True, False, True]),
        np.array([1, 2, 3]),
        np.array([4.0, 7.0, 5.0]),
    )
    second = (
        None,
        np.array([np.inf, np.inf, 1.0]),
        None,
        np.array([4, 1, 4, 4]),
        np.array([2.0, 3.0, 1.0, 0.0]),
    )
    third = (None, None, None, np.array([1, 4]), np.array([1.0, 0.5]))
    small_graph_compact._guide(root, second, third, prior, 5, 4)
    assert root[4].tolist() == [3.0, 7.0, 4.5]
    assert second[1].tolist() == [np.inf, 2.75, 1.0]
    assert second[4].tolist() == [1.5, 3.0, 0.75, 0.0]
    assert third[4].tolist() == [1.0, 0.375]


@pytest.mark.parametrize("mode", [None, 12, "shared"])
def test_guide_requires_a_shared_class_model(tmp_path, mode):
    with pytest.raises(ValueError, match="english-guide"):
        small_bundle.build(tmp_path / "missing.pyz", 1, english_grammar=mode, english_guide=True)
