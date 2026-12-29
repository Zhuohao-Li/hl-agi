from contextlib import contextmanager

import pytest

from experiments.asr import kaldi_trials as trials


@pytest.mark.parametrize("split", ["train", "blind", "holdout", "fresh", "check"])
def test_never_search_evaluation_labels(tmp_path, split):
    with pytest.raises(ValueError, match="dev and validation"):
        list(trials.trial(tmp_path, "seed", "en", split))


def test_fixed_grid_counts_missing_predictions(tmp_path, monkeypatch):
    data = tmp_path / "en/data/validation"
    data.mkdir(parents=True)
    (data / "text").write_text("u hi\nv hello world\n")
    (data / "id_map.tsv").write_text("u first\nv second\n")

    class Fusion:
        def predict(self, *, large):
            assert large
            return {"u": ["hi"]}

        def mix(self, *, primary, weight, penalty):
            assert primary in ("large_direct", "full")
            assert weight in (0.5, 0.7, 0.9, 1)
            assert penalty in (0, -1.5)
            return {"v": ["hello", "world"]}

    @contextmanager
    def session(root, split):
        assert root == tmp_path / "speed/en"
        assert split == "validation"
        yield Fusion()

    monkeypatch.setattr(trials.kaldi_fusion, "session", session)
    rows = list(trials.trial(tmp_path, "speed", "en", "validation", full=True))
    assert len(rows) == 17 and len({row[3] for row in rows}) == 17
    assert rows[0][4:] == (2, 3, 1, 2)
    assert all(row[4:] == (2, 3, 2, 1) for row in rows[1:])


def test_two_acoustic_fits_keep_one_graph_and_split_vox_mass(tmp_path, monkeypatch):
    class Fake:
        def blend(self, sources):
            assert {s.graph for s in sources} in ({"full"}, {"full", "vox", "adapt"})
            views = [s for s in sources if s.graph == "full"]
            assert {s.root for s in views} == {tmp_path / "en", tmp_path / "scale/en"}
            assert len({(s.lmwt, s.temperature) for s in views}) == 1
            assert all(v == 1 for v in sources.values())
            return {"id": ["word"]}

    @contextmanager
    def session(*args):
        yield Fake()

    monkeypatch.setattr(trials.kaldi_fusion, "session", session)
    rows = list(trials.calibrated(tmp_path / "scale/en", "en", "dev", "full", tmp_path / "en"))
    assert len({k for k, _ in rows}) == len(rows) == 16
    assert sum(k.endswith("_vox") for k, _ in rows) == 8


def test_bad_calibration_grid_rejected(tmp_path):
    for opts in (
        {"companion": "seed"},
        {"calibrate": "full"},
        {"calibrate": "direct", "full": True},
    ):
        with pytest.raises(ValueError):
            list(trials.trial(tmp_path, "seed", "zh", "dev", **opts))
