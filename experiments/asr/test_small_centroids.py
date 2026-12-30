"""Centroid tests use synthetic Gaussians and never invoke Kaldi."""

from io import BytesIO

import numpy as np
import pytest

from experiments.asr import small_acoustic as sat
from experiments.asr import small_centroids as codec
from experiments.asr import small_storage
from experiments.asr.test_small_acoustic import _model


@pytest.fixture
def model(tmp_path):
    source = tmp_path / "model"
    source.mkdir()
    (source / "final.mdl").write_bytes(_model(0.13))
    (source / "final.alimdl").write_bytes(_model(-0.23))
    for name in sat._SIDE:
        (source / name).write_bytes(name.encode())
    return source


@pytest.mark.parametrize("n", [1, 1024, 1025, 100003])
def test_entropy_round_trip_and_escapes(n):
    rng = np.random.default_rng(7821)
    values = rng.integers(-48, 49, size=n, dtype="i2")
    values[::7] = -32767
    values[1::7] = 32767
    ctx = rng.integers(0, 256, size=n, dtype="u1")
    meta = BytesIO()
    data = codec._encode(meta, values, ctx)
    restored = codec._decode(BytesIO(meta.getvalue()), BytesIO(data), ctx)
    np.testing.assert_array_equal(restored, values)
    with pytest.raises(ValueError):
        codec._decode(BytesIO(meta.getvalue()), BytesIO(data[:-1]), ctx)
    with pytest.raises(ValueError):
        codec._decode(BytesIO(meta.getvalue()), BytesIO(data + bytes(2)), ctx)


@pytest.mark.parametrize("step, correction", [(185, 475), (295, 600)])
def test_pair_rebuild(model, tmp_path, step, correction):
    payload = codec.pack(model, step, correction)
    assert payload.startswith(codec.MAGIC)
    assert payload == codec.pack(model, step, correction)
    assert payload == small_storage.store("acoustic/en.sat", payload)
    assert payload == small_storage.restore("acoustic/zh.sat", payload)

    original = {p.name: p.read_bytes() for p in model.iterdir()}
    model.rename(tmp_path / "offline")
    out = tmp_path / "fresh"
    sat.unpack(payload, out)
    assert set(original) == {p.name for p in out.iterdir()}
    for name in sat._SIDE:
        assert (out / name).read_bytes() == original[name]
    for name in sat._MODELS:
        before = sat._read(original[name])
        after = sat._read((out / name).read_bytes())
        assert after[:2] == before[:2]
        weights = np.frombuffer(after[2], "<f4")
        assert np.all(weights > 0)
        np.testing.assert_allclose(np.add.reduceat(weights, [0, 2]), 1, atol=1e-7)
        mean, logp = after[3]
        assert np.max(np.abs(before[3][1] - logp)) < 0.5
        assert np.max(np.abs(before[3][0] - mean) * np.exp(0.5 * logp)) < 0.5


def test_sparse_residual_and_stable_centroids():
    rng = np.random.default_rng(8021)
    counts = np.array([4, 8, 16, 32])
    n = counts.sum()
    logweights = rng.integers(1, 110, size=(2, n), dtype="u1")
    weights = codec._normalize(logweights, counts)
    target = rng.normal(size=(2, n, 19))
    primary, qa = codec._primary(target, counts, weights, 185)
    rebuilt, _ = codec._primary(qa, counts, weights, 185, decode=True)
    np.testing.assert_array_equal(primary, rebuilt)
    target = target + rng.normal(scale=0.24, size=target.shape)
    qb = codec._correction(target, primary, weights[1], counts, 480)
    assert 0 < np.count_nonzero(qb) < qb.size
    restored = codec._correction(qb, primary, weights[1], counts, 480, decode=True)
    assert np.mean((target - restored) ** 2) < np.mean((target - primary) ** 2)


def test_bad_parameters_corruption_and_overwrite(model, tmp_path):
    for bad in [0, True, 4.5, -1, 2100]:
        with pytest.raises(ValueError, match="steps"):
            codec.pack(model, bad, 475)
        with pytest.raises(ValueError, match="steps"):
            codec.pack(model, 185, bad)
    payload = codec.pack(model)
    for bad in (payload[:-1], payload + b"\0", b"BAD!" + payload[4:]):
        with pytest.raises(ValueError, match="checksum"):
            codec.unpack(bad, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    sentinel = tmp_path / "final.mdl"
    sentinel.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        codec.unpack(payload, tmp_path)
    assert sentinel.read_bytes() == b"keep"
    assert not (tmp_path / "tree").exists()


def test_bundle_uses_centroid_steps_on_validated_export(tmp_path, monkeypatch):
    from experiments.asr import small_bundle, small_mmi

    base = tmp_path / "base"
    fit = tmp_path / "fit"
    seen = []

    def validate(work, source, lang, raw_base):
        seen.append((work, source, lang, raw_base))

    monkeypatch.setattr(small_mmi, "packed", validate)
    monkeypatch.setattr(codec, "pack", lambda source, step, si: (source, step, si))
    config = small_bundle._precision("mandarin", 295, 560, None, "centroid")
    assert small_bundle._acoustic("zh", base, fit, config) == (fit / "export/exp/sat", 295, 560)
    assert seen == [(fit, base, "zh", small_bundle.BASE)]
    for step, si, bits in [(None, 560, None), (295, None, None), (295, 560, 15)]:
        with pytest.raises(ValueError, match="Centroid"):
            small_bundle._precision("mandarin", step, si, bits, "centroid")
