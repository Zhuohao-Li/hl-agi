import numpy as np
import pytest

from experiments.asr.small_merge import merge


def fixture():
    rng = np.random.default_rng(98421)
    counts = np.array([1, 2, 5, 8, 17, 29], "i4")
    n = int(counts.sum())
    size = np.empty(len(counts), "u1,<i4")
    size["f0"], size["f1"] = 4, counts

    def weights():
        w = rng.uniform(0.05, 0.8, n)
        sums = np.add.reduceat(w, np.cumsum(counts) - counts)
        return (w / np.repeat(sums, counts)).astype("<f4").tobytes()

    return (
        "sat",
        b"transition-model",
        size.tobytes(),
        weights(),
        weights(),
        rng.normal(size=(2, n, 8)).astype("f4"),
        rng.normal(size=(2, n, 8)).astype("f4"),
    )


def moments(bundle, side):
    n = np.frombuffer(bundle[2], "u1,<i4")["f1"]
    w = np.frombuffer(bundle[3 + side], "<f4").astype("f8")
    mu, lp = bundle[5 + side].astype("f8")
    assert (n > 0).all() and (w > 0).all()
    stats = np.column_stack((w, w[:, None] * mu, w[:, None] * (mu * mu + np.exp(-lp))))
    return np.add.reduceat(stats, np.cumsum(n) - n, axis=0)


@pytest.mark.parametrize("goal", [6, 7, 24, 43, 61, 62])
def test_both_heads_keep_pdf_moments_and_numbering(goal):
    data = fixture()
    out = merge(data, goal)
    assert out[:2] == data[:2]
    assert np.frombuffer(out[2], "u1,<i4")["f1"].sum() == goal
    for k in (0, 1):
        assert len(out[3 + k]) == 4 * goal and out[5 + k].shape == (2, goal, 8)
        np.testing.assert_allclose(moments(out, k), moments(data, k), atol=1e-6)
    if goal == 62:
        assert out is data


@pytest.mark.parametrize("goal", [0, 5, 63, 15.1])
def test_invalid_budget(goal):
    with pytest.raises(ValueError):
        merge(fixture(), goal)


def test_correspondences_are_shared():
    data = list(fixture())
    size = np.array([(4, 3)], "u1,<i4").tobytes()
    prob = np.full(3, 1 / 3, "<f4").tobytes()
    sat = np.array([[[0], [0.1], [30]], [[0], [0], [0]]], "f4")
    si = np.array([[[3], [7], [7.1]], [[0], [0], [0]]], "f4")
    out = merge((*data[:2], size, prob, prob, sat, si), 2, share=0.0)
    # SAT groups 0 and 1. Independent SI clustering would instead group 1 and 2.
    np.testing.assert_allclose(out[5][0, :, 0], [0.05, 30.0])
    np.testing.assert_allclose(out[6][0, :, 0], [5.0, 7.1])


def test_adaptive_protects_the_more_dissimilar_state():
    size = np.array([(4, 2), (4, 2)], "u1,<i4").tobytes()
    prob = np.full(4, 0.5, "<f4").tobytes()
    model = np.array([[[0], [0.1], [0], [10]], [[0], [0], [0], [0]]], "f4")
    out = merge(("sat", b"header", size, prob, prob, model, model), 3)
    np.testing.assert_array_equal(np.frombuffer(out[2], "u1,<i4")["f1"], [1, 2])
    np.testing.assert_allclose(out[5][0, :, 0], [0.05, 0.0, 10.0])


def test_merge_is_offline_and_preserves_kaldi_topology(tmp_path):
    from experiments.asr import small_acoustic, small_bundle
    from experiments.asr.test_small_lattice import _synthetic

    source = _synthetic(tmp_path / "sat", 8)
    params = small_bundle._precision("english", 185, 420, None, "wiener")
    blob = small_bundle._acoustic("en", source, None, params, gaussians=23)
    target = tmp_path / "decoded"
    small_acoustic.unpack(blob, target)
    learned = small_acoustic._load(source)
    restored = small_acoustic._load(target)
    assert learned[1] == restored[1] and len(learned[2]) == len(restored[2])
    assert restored[5].shape == restored[6].shape == (2, 23, 8)
    assert "small_merge" not in small_bundle.MODULES
    with pytest.raises(ValueError, match="english-gaussians"):
        small_bundle.build(tmp_path / "bad.pyz", 100, english_gaussians=23)


@pytest.mark.parametrize("count,codec", [(0, "lattice"), (True, "wiener"), (10, "relative")])
def test_invalid_mandarin_merge_is_rejected_before_reading_models(tmp_path, count, codec):
    from experiments.asr import small_bundle

    with pytest.raises(ValueError, match="mandarin-gaussians"):
        small_bundle.build(
            tmp_path / "bad.pyz", 100, mandarin_gaussians=count, mandarin_codec=codec
        )


def test_gaussian_budgets_are_specific_to_the_primary_model(tmp_path, monkeypatch):
    from experiments.asr import small_bundle, small_en, small_graph, small_zh

    targets = {}

    def acoustic(name, *args, gaussians, training):
        assert training == small_bundle._sat_paths(name, False)[1]
        targets[name] = gaussians
        return b"model"

    monkeypatch.setattr(
        small_bundle.small_recipes, "pack", lambda src, dest: dest.mkdir(parents=True)
    )
    for module in (small_en, small_graph, small_zh):
        monkeypatch.setattr(module, "pack", lambda *args, **kwargs: None)
    monkeypatch.setattr(small_bundle, "_acoustic", acoustic)
    small_bundle.build(
        tmp_path / "dual.pyz",
        1,
        adapted=False,
        english_codec="wiener",
        english_step=190,
        english_si_step=420,
        english_gaussians=60000,
        mandarin_codec="lattice",
        mandarin_step=250,
        mandarin_si_step=540,
        mandarin_gaussians=50000,
    )
    assert targets == {"en": 60000, "zh": 50000, "tree": None}
