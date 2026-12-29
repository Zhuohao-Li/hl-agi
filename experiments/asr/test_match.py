"""Check the batched speech matchers against a scalar dynamic program."""

import numpy as np
import pytest

from experiments.asr import match


def _frames(*values):
    return np.repeat(np.array(values, dtype=np.int8)[:, None], 13, axis=1)


def _scalar(query, reference):
    t, u = len(query), len(reference)
    table = np.full((t + 1, u + 1), np.inf)
    table[0, 0] = 0
    for i, a in enumerate(query, 1):
        for j, b in enumerate(reference, 1):
            delta = a.astype(float) - b
            cost = np.sum(delta**2)
            table[i, j] = min(
                table[i - 1, j] + cost,
                table[i, j - 1] + cost,
                table[i - 1, j - 1] + 2 * cost,
            )
    return table[t, u] / ((t + u) * query.shape[1])


@pytest.mark.parametrize("method", [match.distances, match.uniform_distances])
def test_identity_empty_batch_and_input_validation(method):
    sample = _frames(-128, 0, 127)
    assert method(sample, []).shape == (0,)
    assert method(sample, [sample.copy()])[0] == 0
    with pytest.raises(ValueError, match="13"):
        method(sample[:, :-1], [sample])
    with pytest.raises(ValueError, match="frame"):
        method(sample, [sample[:0]])
    with pytest.raises(TypeError, match="int8"):
        method(sample.astype(float), [sample])


@pytest.mark.parametrize("method", [match.distances, match.uniform_distances])
def test_scale_symmetry_and_no_int8_overflow(method):
    a = _frames(-128)
    b = _frames(127, 127, 127)
    assert method(a, [b])[0] == method(b, [a])[0] == 255**2
    np.testing.assert_array_equal(method(a, [b, b[:1], a]), [255**2, 255**2, 0])


def test_dtw_matches_stretched_syllables_that_uniform_scaling_misses():
    query = _frames(0, 0, 0, 8, 12)
    stretched = _frames(0, 8, 8, 8, 12)
    imperfect = _frames(0, 0, 0, 8, 10)
    refs = [stretched, imperfect]
    np.testing.assert_allclose(match.uniform_distances(query, refs), [128 / 5, 4 / 5])
    scores = match.distances(query, refs)
    assert scores[0] == 0 < scores[1]


def test_dtw_cannot_skip_a_bad_prefix_or_suffix():
    assert match.distances(_frames(9, 6, 0, 0), [_frames(0)])[0] == (2 * 81 + 36) / 5
    assert match.distances(_frames(0), [_frames(0, 0, 6, 9)])[0] == (36 + 81) / 5


def test_batched_alignment_matches_scalar_in_original_order(monkeypatch):
    rng = np.random.default_rng(12)
    refs = [rng.integers(-128, 128, (u, 13), dtype=np.int8) for u in (5, 12, 1, 6, 8, 5, 2)]
    for t in (1, 4, 9, 13):
        query = rng.integers(-128, 128, (t, 13), dtype=np.int8)
        expected = [_scalar(query, ref) for ref in refs]
        monkeypatch.setattr(match, "_MAX_CELLS", 10_000)
        np.testing.assert_array_equal(match.distances(query, refs), expected)
        monkeypatch.setattr(match, "_MAX_CELLS", 12 * t * 2)
        np.testing.assert_array_equal(match.distances(query, refs), expected)
        np.testing.assert_array_equal([match.distances(r, [query])[0] for r in refs], expected)


def test_uniform_uses_midpoints_for_unequal_lengths():
    a, b = _frames(1, 5), _frames(1, 5, 0)
    assert match.uniform_distances(a, [b])[0] == 25 / 3
    assert match.uniform_distances(b, [a])[0] == 25 / 3
