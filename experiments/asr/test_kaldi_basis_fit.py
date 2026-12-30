"""Acoustic weighting for English speaker adaptation without a Kaldi installation."""

import numpy as np
import pytest

from experiments.asr import kaldi_basis_fit as fit


def test_mixture_moments_include_covariance_and_bias():
    p = np.array([1.0, 3.0])
    means = np.array([[1, 2], [0, -3]])
    precision = np.array([[2, 4], [1, 1]])
    expected = np.zeros((2, 3, 3))
    for w, m, q in zip(p, means, precision, strict=True):
        vector = [*m, 1]
        second = np.outer(vector, vector) + np.diag([1 / q[0], 1 / q[1], 0])
        for axis in range(2):
            expected[axis] += w / 4 * q[axis] * second
    np.testing.assert_allclose(fit.moments(p, means, precision), expected)
    for bad in (np.zeros_like(precision), precision * np.nan, precision[1:]):
        with pytest.raises(ValueError):
            fit.moments(p, means, bad)


def test_precision_can_outweigh_a_larger_raw_speaker_shift():
    blocks = fit.moments(np.ones(1), np.zeros((1, 2)), np.array([[1, 25]]))
    delta = np.zeros((3, 6))
    delta[0, 2] = 2
    delta[1, 5] = 1
    delta[2, 0] = 1
    basis = fit.directions(delta, blocks, 3)
    # First, the highly precise second bias. Last, a scale change with
    # equal contributions from feature covariance and the log determinant.
    expected = np.zeros((3, 6))
    expected[0, 5] = 0.2
    expected[1, 2] = 1.0
    expected[2, 0] = 1 / np.sqrt(2)
    np.testing.assert_allclose(np.abs(basis), expected)
    with pytest.raises(ValueError, match="variation"):
        fit.directions(0 * delta, blocks, 1)
    with pytest.raises(ValueError, match="Incompatible"):
        fit.directions(delta, blocks, 4)


def test_pack_reads_the_original_gmm_and_speaker_transforms(tmp_path, monkeypatch):
    (tmp_path / "final.mdl").write_bytes(b"original")
    monkeypatch.setattr(fit.small_adapt, "_DIM", 2)
    monkeypatch.setattr(fit.small_adapt, "_WIDTH", 6)
    monkeypatch.setattr(fit.small_adapt, "_RANK", 1)
    transform = np.eye(2, 3)
    transform[1, 2] = 2.0
    monkeypatch.setattr(fit.small_adapt, "_transforms", lambda sat: [transform.ravel()])

    def read(data):
        assert data == b"original"
        return None, None, np.ones(1, "<f4").tobytes(), np.array([[[0, 0]], [[0, np.log(4)]]])

    monkeypatch.setattr(fit.small_acoustic, "_read", read)
    file = tmp_path / "basis"
    fit.small_adapt.unpack(fit.pack(tmp_path), file)
    row = file.read_text().split("[")[1].split("]")[0]
    np.testing.assert_allclose(np.fromstring(row, sep=" "), [0, 0, 0, 0, 0, 0.5])
