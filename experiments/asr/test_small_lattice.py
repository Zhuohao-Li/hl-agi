"""Local synthetic reconstruction checks for the lattice GMM codec."""

import numpy as np
import pytest

from experiments.asr import small_acoustic as sat
from experiments.asr import small_bundle, small_centroids, small_storage
from experiments.asr import small_lattice as codec
from experiments.asr.test_small_acoustic import _model


def _synthetic(root, dim):
    root.mkdir()
    rng = np.random.default_rng(20383)
    counts = np.array([5, 12, 1, 15, 3, 9])
    n = counts.sum()
    header = b"\x00B<TransitionModel> layout </TransitionModel> <DIMENSION> " + sat._int(dim)
    header += b"<NUMPDFS> " + sat._int(len(counts))
    for name in sat._SIDE:
        (root / name).write_bytes(name.encode())
    params = rng.normal(scale=0.5, size=(2, n, dim))
    for name in sat._MODELS:
        weights = small_centroids._normalize(rng.integers(5, 60, (2, n)), counts)[0]
        params += rng.normal(scale=0.11, size=params.shape)
        (root / name).write_bytes(small_centroids._model(header, counts, weights, params))
    return root


def test_lattice_even_sum_and_half_shift():
    rng = np.random.default_rng(20388)
    values = rng.uniform(-6, 6, size=(100, 40))
    codes = codec._lattice(values)
    restored = codec._lattice(codes, decode=True)
    np.testing.assert_array_equal(codec._lattice(restored), codes)
    groups = restored.reshape(-1, 8)
    assert np.any(groups % 1 == 0.5) and np.any(groups % 1 == 0)
    np.testing.assert_array_equal(groups % 1, (groups[:, 0:1] % 1).repeat(8, axis=1))
    assert np.all(groups.sum(1) % 2 == 0)
    assert np.max(((values - restored) ** 2).reshape(-1, 8).sum(1)) <= 1


@pytest.mark.parametrize("dim", [3, 40])
def test_rebuild_topology_and_parameters(tmp_path, dim):
    src = _synthetic(tmp_path / "src", dim)
    full = sat._load(src)
    blob = codec.pack(src, 185, 420)
    assert blob == codec.pack(src, 185, 420)
    assert small_storage.store("acoustic/en.sat", blob) == blob
    assert small_storage.restore("acoustic/en.sat", blob) == blob
    src.rename(tmp_path / "unavailable")
    out = tmp_path / "restored"
    sat.unpack(blob, out)
    restored = sat._load(out)
    assert restored[1:3] == full[1:3]
    for name in sat._SIDE:
        assert (out / name).read_bytes() == name.encode()
    counts = np.frombuffer(restored[2], "u1,<i4")["f1"]
    for raw, x, y in zip(restored[3:5], full[5:], restored[5:], strict=True):
        w = np.frombuffer(raw, "<f4")
        assert np.all(w > 0)
        np.testing.assert_allclose(np.add.reduceat(w, np.cumsum(counts) - counts), 1, atol=1e-6)
        assert np.sqrt(np.mean((x - y) ** 2)) < 0.2
    with pytest.raises(FileExistsError):
        codec.unpack(blob, out)


def test_legacy_and_invalid_inputs(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name, off in zip(sat._MODELS, [0.13, -0.23], strict=True):
        (src / name).write_bytes(_model(off))
    for name in sat._SIDE:
        (src / name).write_bytes(name.encode())
    before = small_centroids.pack(src)
    blob = codec.pack(src)
    assert before.startswith(b"GMC3") and blob.startswith(b"GMC4")
    assert small_centroids.pack(src) == before
    for bad in [blob[:-1], blob + b"bad", before]:
        with pytest.raises(ValueError):
            codec.unpack(bad, tmp_path / "corrupt")
    assert not (tmp_path / "corrupt").exists()


def test_bundle_allocation_requires_both_steps(tmp_path):
    src = _synthetic(tmp_path / "sat", 8)
    config = small_bundle._precision("english", 185, 420, None, "lattice")
    assert small_bundle._acoustic("en", src, None, config) == codec.pack(src, 185, 420)
    for args in [(185, None, None), (0, 420, None), (185, 420, 15)]:
        with pytest.raises(ValueError, match="Lattice"):
            small_bundle._precision("english", *args, "lattice")


def test_full_shrink_is_an_encoder_option(tmp_path):
    src = _synthetic(tmp_path / "src", 40)
    previous = codec.pack(src, 172, 420)
    assert previous == codec.pack(src, 172, 420, full_shrink=False)
    updated = codec.pack(src, 172, 420, full_shrink=True)
    config = small_bundle._precision("english", 172, 420, None, "wiener")
    assert updated == small_bundle._acoustic("en", src, None, config)
    assert updated != previous
    assert updated == codec.pack(src, 172, 420, full_shrink=True)
    assert updated.startswith((b"GMC4", b"GMC5", b"GMC6"))
    sat.unpack(updated, tmp_path / "restored")
    before = sat._load(src)
    after = sat._load(tmp_path / "restored")
    assert after[1:3] == before[1:3]
    assert all(np.all(np.isfinite(x)) for x in after[5:])
