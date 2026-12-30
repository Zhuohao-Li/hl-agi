"""Pure synthetic checks for the predictive SAT2 wrapper."""

import bz2

import numpy as np
import pytest

from experiments.asr import small_acoustic as sat
from experiments.asr.small_fidelity import (
    _filter,
    _regression,
    decode,
    doubled,
    encode,
    expand,
    nearest,
    pack,
)


def _model(offset, dim=8):
    out = bytearray(b"\x00B<TransitionModel> test </TransitionModel> ")
    out += b"<DIMENSION> " + sat._int(dim) + b"<NUMPDFS> " + sat._int(2)
    for weights in ([0.4, 0.6], [1.0]):
        n = len(weights)
        vec = sat._int(n)
        shape = vec + sat._int(dim)
        x = np.linspace(-1, 1, n * dim, dtype="<f4")
        precision = np.exp(x / 3 - offset)
        out += b"<DiagGMM> <WEIGHTS> FV " + vec + np.asarray(weights, "<f4").tobytes()
        out += b"<MEANS_INVVARS> FM " + shape + ((x + offset) * precision).tobytes()
        out += b"<INV_VARS> FM " + shape + precision.tobytes() + b"</DiagGMM> "
    return bytes(out)


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    (src / "final.mdl").write_bytes(_model(0.13))
    (src / "final.alimdl").write_bytes(_model(-0.23))
    for name in sat._SIDE:
        (src / name).write_bytes(name.encode())
    return src


@pytest.mark.parametrize("n", [1, 7, 1024, 1111, 32768])
def test_entropy_code(n):
    rng = np.random.default_rng(7)
    x = rng.laplace(0, 2, (4, n)).astype("i4")
    x[0] = 0
    x[1, 0] = -32768
    x[-1, -1] = 32767
    data = encode(x)
    np.testing.assert_array_equal(decode(data, *x.shape), x)
    with pytest.raises(ValueError):
        decode(data + b"bad", *x.shape)


def test_triangular_prediction_inverse():
    rng = np.random.default_rng(42)
    x = rng.integers(-100, 101, (160, 199), dtype="i4")
    c = _regression(x)
    np.testing.assert_array_equal(_filter(_filter(x, c, False), c, True), x)


def test_lattice_parity_and_error():
    rng = np.random.default_rng(123)
    x = rng.normal(0, 5, (4096, 40))
    q = nearest(x)
    y = doubled(q).reshape(-1, 8)
    assert (y.sum(axis=1) % 4 == 0).all()
    assert ((y % 2) == (y[:, :1] % 2)).all()
    assert ((y / 2 - x.reshape(-1, 8)) ** 2).sum(axis=1).max() <= 1 + 1e-7
    assert np.mean((y / 2 - x.reshape(-1, 8)) ** 2) < 0.075
    with pytest.raises(ValueError):
        nearest(x[:, :9])


@pytest.mark.parametrize("lattice", [False, True])
def test_model_roundtrip(source, tmp_path, lattice):
    data = pack(source, 64, 112, lattice=lattice)
    assert data == pack(source, 64, 112, lattice=lattice)
    if not lattice:
        assert expand(data) == bz2.decompress(sat.pack_relative(source, 64, 112, weight_bits=15))
    with pytest.raises(ValueError):
        expand(data[:-1])
    out = tmp_path / "out"
    sat.unpack(data, out)
    for name in sat._SIDE:
        assert (source / name).read_bytes() == (out / name).read_bytes()
    for name, step in zip(sat._MODELS, (0.064, 0.112), strict=True):
        h, n, w, a = sat._read((source / name).read_bytes())
        head, count, weight, b = sat._read((out / name).read_bytes())
        assert (h, n, sat._grid_weights(n, w, 15)) == (head, count, weight)
        assert np.max(abs(b[0] - a[0]) * np.exp(0.5 * b[1])) <= step + 1e-6
        assert np.max(abs(b[1] - a[1])) <= np.sqrt(2.0) * step + 1e-6


def test_standalone_zipapp(source, tmp_path):
    """The loader can only see its compressed seed and three embedded modules."""
    import subprocess
    import sys
    import zipfile
    from pathlib import Path

    app = tmp_path / "standalone.pyz"
    root = Path(sat.__file__).parent
    with zipfile.ZipFile(app, "w") as z:
        z.writestr("experiments/__init__.py", "")
        z.writestr("experiments/asr/__init__.py", "")
        for file in (
            Path(__file__).with_name("small_fidelity.py"),
            root / "small_acoustic.py",
            root / "small_sat_storage.py",
        ):
            z.write(file, f"experiments/asr/{file.name}")
        z.writestr("seed", pack(source, 56, 100))
        z.writestr(
            "__main__.py",
            """
from experiments.asr.small_acoustic import unpack
import sys
from zipfile import ZipFile
with ZipFile(sys.argv[0]) as archive:
    unpack(archive.read('seed'), 'out')
""",
        )
    source.rename(tmp_path / "unused")
    subprocess.run([sys.executable, "-IB", app], check=True, cwd=tmp_path)
    assert {p.name for p in (tmp_path / "out").iterdir()} == {*sat._MODELS, *sat._SIDE}
    sat._load(tmp_path / "out")


def test_predictive_packaging_protects_precision(source):
    from experiments.asr import small_bundle

    for codec in ("e8", "predictive"):
        settings = small_bundle._precision("english", 24, 40, None, codec)
        data = small_bundle._acoustic("en", source, None, settings)
        assert data == pack(source, 24, 40, lattice=codec == "e8")
        with pytest.raises(ValueError, match="15-bit"):
            small_bundle._precision("english", 24, 40, 16, codec)
        with pytest.raises(ValueError, match="requires --english-step"):
            small_bundle._precision("english", None, None, None, codec)
    with pytest.raises(ValueError, match="even steps"):
        small_bundle._precision("mandarin", 23, 40, None, "e8")
