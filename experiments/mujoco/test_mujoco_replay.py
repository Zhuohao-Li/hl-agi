"""Offline checks for the comparison protocol; no simulator or downloads."""

from types import SimpleNamespace

import pytest

from experiments.mujoco.replay import compare, references


def test_comparison_includes_failures_and_checks_every_field():
    expected = {s: (1.0, 50, "finished") for s in range(4)}
    observed = [
        SimpleNamespace(seed=0, score=1.0, steps=50, outcome="finished"),
        SimpleNamespace(seed=1, score=1.0, steps=12, outcome="finished"),
        SimpleNamespace(seed=2, score=1.0, steps=50, outcome="unhealthy"),
        SimpleNamespace(seed=3, score=-3.0, steps=50, outcome="finished"),
    ]
    assert compare(expected, observed) == (4, 1, 3, 3, "1.000000", "0.000000", "-1.000000")


def test_comparison_rejects_missing_or_mispaired_starts():
    expected = {17: (1.0, 50, "finished")}
    with pytest.raises(ValueError):
        compare(expected, [])
    with pytest.raises(ValueError, match="Expected seed"):
        compare(expected, [SimpleNamespace(seed=18)])


def test_reject_modified_download(tmp_path):
    cache = tmp_path / "episodes.csv"
    cache.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Unexpected reference"):
        references(cache)
