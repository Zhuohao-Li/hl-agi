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
