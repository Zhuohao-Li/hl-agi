import bz2
import struct

import numpy as np
import pytest

from experiments.asr import small_acoustic as codec


def _model(offset):
    # Two non-uniform mixtures, dimensions and means unlike either real corpus.
    data = bytearray(b"\x00B<TransitionModel> test </TransitionModel> ")
    data += b"<DIMENSION> \x04\x03\0\0\0<NUMPDFS> \x04\x02\0\0\0"
    for weights in ([0.4, 0.6], [1.0]):
        n = len(weights)
        vec = struct.pack("<Bi", 4, n)
        shape = vec + b"\x04\x03\0\0\0"
        x = np.arange(n * 3, dtype="<f4") - 2
        precision = np.exp(x / 3 - offset)
        data += b"<DiagGMM> <GCONSTS> FV " + vec + bytes(4 * n)
        data += b"<WEIGHTS> FV " + vec + np.asarray(weights, "<f4").tobytes()
        data += b"<MEANS_INVVARS> FM " + shape + ((x + offset) * precision).tobytes()
        data += b"<INV_VARS> FM " + shape + precision.tobytes() + b"</DiagGMM> "
    return bytes(data)


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "model"
    src.mkdir()
    (src / "final.mdl").write_bytes(_model(0.13))
    (src / "final.alimdl").write_bytes(_model(-0.23))
    for name in ("tree", "cmvn_opts", "splice_opts", "final.mat"):
        (src / name).write_bytes(name.encode())
    return src


@pytest.mark.parametrize("bits", [15, 16])
def test_probability_grid_preserves_tiny_components_and_each_mixture(bits):
    sizes = codec._int(3) + codec._int(2) + codec._int(1)
    original = np.asarray([1e-5, 0.71233, 0.28766, 0.2, 0.8, 1.0], dtype="<f4")
    raw = codec._grid_weights(sizes, original.tobytes(), bits)
    decoded = np.frombuffer(raw, "<f4")
    assert decoded[0] == original[0]
    assert decoded[-1] == 1
    assert np.all(decoded > 0)
    assert not np.array_equal(original, decoded)
    assert np.max(np.abs(decoded - original)) <= 1 / (1 << bits)
    np.testing.assert_allclose(np.add.reduceat(decoded, [0, 3, 5]), 1, rtol=1e-7)
    with pytest.raises(ValueError, match="Unnormalized"):
        codec._grid_weights(sizes, (original / 2).tobytes(), bits)
    with pytest.raises(ValueError, match="Invalid Gaussian"):
        codec._grid_weights(sizes, raw[:-4], bits)
    with pytest.raises(ValueError, match="probability grid"):
        codec._grid_weights(sizes, raw, 8)


def test_weight_grid_is_optional_and_uses_existing_sat2_reader(source, tmp_path):
    old, rounded = tmp_path / "old", tmp_path / "rounded"
    codec.unpack(codec.pack_relative(source, 24, 40), old)
    codec.unpack(codec.pack_relative(source, 24, 40, weight_bits=15), rounded)
    for key in ("final.mdl", "final.alimdl"):
        header, counts, weights, pair = codec._read((old / key).read_bytes())
        assert weights == codec._read((source / key).read_bytes())[2]
        h, n, w, updated = codec._read((rounded / key).read_bytes())
        assert (h, n) == (header, counts)
        assert w == codec._grid_weights(n, weights, 15)
        np.testing.assert_array_equal(updated, pair)


@pytest.mark.parametrize("bits", [6, 10, 12, 13])
def test_reconstruct_without_originals(source, tmp_path, bits):
    data = codec.pack(source, bits)
    originals = {p.name: p.read_bytes() for p in source.iterdir()}
    source.rename(tmp_path / "offline")
    out = tmp_path / "restored"
    codec.unpack(data, out)
    assert {p.name for p in out.iterdir()} == originals.keys()
    for name, original in originals.items():
        restored = (out / name).read_bytes()
        if name in ("final.mdl", "final.alimdl"):
            before, after = codec._read(original), codec._read(restored)
            assert before[:3] == after[:3]  # headers, counts, weights
            for i in (0, 1):
                bound = 2 ** (i + 1 - bits) + 1e-6
                np.testing.assert_allclose(after[3][i], before[3][i], atol=bound, rtol=0)
        else:
            assert restored == original


def test_reject_inconsistent_or_clipped_models(source):
    path = source / "final.mdl"
    path.write_bytes(path.read_bytes().replace(b"test", b"changed"))
    with pytest.raises(ValueError, match="topology"):
        codec.pack(source)
    path.write_bytes(_model(19.0))
    with pytest.raises(ValueError, match="out of range"):
        codec.pack(source, 13)
    with pytest.raises(ValueError, match="bits"):
        codec.pack(source, 5)


def test_corruption_and_overwrite(source, tmp_path):
    data = codec.pack(source)
    with pytest.raises(ValueError, match="compressed"):
        codec.unpack(data[:-1], tmp_path / "broken")
    sentinel = tmp_path / "final.mdl"
    sentinel.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        codec.unpack(data, tmp_path)
    assert sentinel.read_bytes() == b"keep"
    assert not (tmp_path / "tree").exists()


@pytest.mark.parametrize("sa,sb", [(24, 48), (8, 8), (40, 80)])
def test_relative_error_bound(source, tmp_path, sa, sb):
    payload = codec.pack_relative(source, sa, sb)
    assert payload == codec.pack_relative(source, sa, sb)
    originals = {p.name: p.read_bytes() for p in source.iterdir()}
    source.rename(tmp_path / "offline")
    out = tmp_path / "relative"
    codec.unpack(payload, out)
    for name in codec._SIDE:
        assert (out / name).read_bytes() == originals[name]
    for name, step in zip(codec._MODELS, [sa / 1000, sb / 1000], strict=True):
        before = codec._read(originals[name])
        after = codec._read((out / name).read_bytes())
        assert before[:3] == after[:3]
        x, y = before[3], after[3]
        # Precision is decoded first. The mean grid uses the decoded standard deviation.
        assert np.max(np.abs(x[1] - y[1])) <= step / np.sqrt(2) + 1e-6
        assert np.max(np.abs(x[0] - y[0]) * np.exp(y[1] / 2)) <= step / 2 + 1e-6


def test_relative_rejects_malformed_payload(source, tmp_path):
    for bad in (0, -3, 1.5, True, 501):
        with pytest.raises(ValueError, match="steps"):
            codec.pack_relative(source, si_step=bad)
    out = tmp_path / "broken"
    payload = codec.pack_relative(source)
    raw = bz2.decompress(payload)
    with pytest.raises(ValueError, match="compressed"):
        codec.unpack(payload[:-1], out)
    with pytest.raises(ValueError, match="parameters"):
        codec.unpack(bz2.compress(raw[:4] + bytes(2) + raw[6:]), out)
    with pytest.raises(ValueError, match="payload"):
        codec.unpack(bz2.compress(raw + b"junk"), out)
    with pytest.raises(ValueError, match="Truncated"):
        codec.unpack(bz2.compress(raw[:-2]), out)
    assert not out.exists()


def test_relative_refuses_wide_overflow_or_overwrite(source, tmp_path):
    with pytest.raises(ValueError, match="range"):
        codec._relative(np.array([[40.0], [0.0]]), (0, 0), 0.001)
    payload = codec.pack_relative(source)
    (tmp_path / "tree").write_bytes(b"safe")
    with pytest.raises(FileExistsError):
        codec.unpack(payload, tmp_path)
    assert (tmp_path / "tree").read_bytes() == b"safe"
    assert not (tmp_path / "final.mdl").exists()
