"""Independent reconstruction of paired GMM targets and occupancy scales."""

import gzip
import lzma
import shutil
import struct
import zlib

import numpy as np
import pytest

from experiments.asr import small_acoustic as sat
from experiments.asr import small_centroids as base
from experiments.asr import small_lattice as codec
from experiments.asr import small_pair
from experiments.asr.test_small_lattice import _synthetic


@pytest.mark.parametrize("dim", [8, 40])
@pytest.mark.parametrize("bound", [None, [0, 10, 5000, 30, 1000, 400]])
def test_pair_reconstruction(tmp_path, dim, bound):
    src = _synthetic(tmp_path / "source", dim)
    occ = np.array([0, 2000, 6000, 50000, 3000, 900])
    _, header, raw, wa, wb, x, y = sat._load(src)
    counts = np.frombuffer(raw, "u1,<i4")["f1"].astype("i4")
    levels = small_pair.allocation(counts, occ, bound)
    assert levels.dtype == np.int8 and np.all(abs(levels.astype(int)) <= 40)
    w = np.frombuffer(wa + wb, "<f4").reshape(2, -1)
    lw = np.rint(-8 * np.log(w)).clip(0, 255).astype("u2")
    weights = base._normalize(2 * lw, counts)
    frame = codec._frame(x.astype("f8"), counts)
    shared = small_pair.share(x, y, weights, counts, 0.14)
    primary, _ = codec._primary(shared, counts, weights, 295, frame, levels=levels)
    _, coef = base._predict(primary, weights, counts, target=y)
    step = np.rint(coef.astype("f8") / 4).astype("i4") * 4
    pred, _ = base._predict(primary, weights, counts, coef=step)
    si = weights[1] * np.repeat(np.exp(levels.astype("f8") / 16), counts)
    q, axes = codec._correction(y, pred, si, counts, 600)
    alignment = codec._correction(q, pred, si, counts, 600, axes=axes)
    data = codec.pack(src, 295, 600, share=0.14, occupancy=occ, boundaries=bound)
    assert data.startswith(b"GMC7")
    src.rename(tmp_path / "moved")
    dest = tmp_path / "out"
    sat.unpack(data, dest)
    for name, mass, arr in zip(sat._MODELS, weights, [primary, alignment], strict=True):
        assert (dest / name).read_bytes() == base._model(header, counts, mass, arr)
    for name in sat._SIDE:
        assert (dest / name).read_bytes() == name.encode()
    for invalid in (data[:-1], data + b"tail"):
        with pytest.raises(ValueError):
            sat.unpack(invalid, tmp_path / "bad")


def test_reject_damaged_levels(tmp_path):
    src = _synthetic(tmp_path / "src", 8)
    data = codec.pack(src, occupancy=np.arange(6) + 1000)
    header_len = int.from_bytes(data[9:13], "little")
    original = lzma.decompress(data[13 : 13 + header_len])
    offset = 4 + sum(5 + (src / side).stat().st_size for side in sat._SIDE)
    _, header, raw, wa, *_ = sat._load(src)
    offset += 5 + len(header) + 2 * (len(raw) // 5) + len(wa) // 2
    corrupt = lzma.compress(original[:offset] + b"\x80" + original[offset + 1 :])
    body = sat._int(len(corrupt)) + corrupt + data[13 + header_len :]
    fixed = data[:4] + struct.pack("<I", zlib.crc32(body)) + body
    with pytest.raises(ValueError, match="Invalid PDF exposure"):
        sat.unpack(fixed, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_joint_only_uses_legacy_encoding(tmp_path):
    src = _synthetic(tmp_path / "source", 8)
    old = codec.pack(src)
    assert old == codec.pack(src, share=0.0, occupancy=None)
    blend = codec.pack(src, share=0.13)
    assert blend != old and blend[:4] in (b"GMC4", b"GMC5", b"GMC6")
    sat.unpack(blend, tmp_path / "decoded")


@pytest.mark.parametrize(
    "bad",
    [
        {"share": -0.1},
        {"share": float("nan")},
        {"share": 2.0},
        {"boundaries": [1] * 6},
        {"occupancy": [1] * 5},
        {"occupancy": [0] * 6},
        {"occupancy": [-1] * 6},
        {"occupancy": [float("nan")] * 6},
        {"occupancy": [1] * 6, "boundaries": [1] * 5},
    ],
)
def test_invalid_options(tmp_path, bad):
    src = _synthetic(tmp_path / "src", 8)
    with pytest.raises(ValueError):
        codec.pack(src, **bad)


def test_complete_lattice_blocks(tmp_path):
    src = _synthetic(tmp_path / "source", 3)
    with pytest.raises(ValueError, match="complete E8"):
        codec.pack(src, occupancy=np.arange(6))


def test_count_both_sides_inside_each_utterance_only():
    stats = np.zeros((2, 3), "i8")
    rows = b"a 0 0 2 2 2 1 1\nb 0 0 1 2 2\nc 1 1\nd 0\n"
    small_pair._add_counts(rows, stats)
    frames, boundaries = stats
    np.testing.assert_array_equal(frames, [5, 5, 5])
    np.testing.assert_array_equal(boundaries, [1, 1, 2])
    for bad in (b"", b"x 3", b"x -1 2", b"x 1 1 garbage"):
        with pytest.raises(ValueError):
            small_pair._add_counts(bad, stats)


def test_training_counts_verify_each_alignment_and_known_exclusions(tmp_path, monkeypatch):
    (tmp_path / "exp").mkdir()
    root = _synthetic(tmp_path / "exp/sat", 8)
    train = tmp_path / "data/train"
    train.mkdir(parents=True)
    (root / "num_jobs").write_text("2")
    (train / "feats.scp").write_bytes(b"a f1\nb f2\nc f3\n")
    counts = train / "utt2num_frames"
    counts.write_bytes(b"a 4\nb 2\nc 1\n")
    (root / "ali.1.gz").write_bytes(gzip.compress(b"a 0 0 1 1\n"))
    last = root / "ali.2.gz"
    last.write_bytes(gzip.compress(b"b 2 2\n"))
    monkeypatch.setattr(small_pair.subprocess, "check_output", lambda cmd, input: input)
    args = root, tmp_path
    with pytest.raises(ValueError, match="Incomplete"):
        small_pair.training_counts(*args)
    with pytest.raises(ValueError, match="exclusion"):
        small_pair.training_counts(*args, missing={b"c": 9})
    result = small_pair.training_counts(*args, missing={b"c": 1})
    np.testing.assert_array_equal(result, [[2, 2, 2, 0, 0, 0], [1, 1, 0, 0, 0, 0]])
    for text in (b"b 1\n", b"a 0 0 1 1\n", b"d 2 2\n"):
        last.write_bytes(gzip.compress(text))
        with pytest.raises(ValueError, match="PDF alignment"):
            small_pair.training_counts(*args)
    counts.write_bytes(b"a 4\nb 2\nd 1\n")
    with pytest.raises(ValueError, match="feature keys"):
        small_pair.training_counts(*args)


def test_paired_bundle_uses_original_alignments_for_a_discriminative_fit(tmp_path, monkeypatch):
    from experiments.asr import small_bundle, small_mmi

    original = _synthetic(tmp_path / "original", 8)
    (original / ".complete").write_bytes(b"train")
    training = shutil.copytree(original, tmp_path / "training")
    fit = tmp_path / "mmi"
    fitted = shutil.copytree(original, fit / "export/exp/sat")
    observed = []
    stats = np.array([[1500, 1000, 3000, 5000, 10000, 2000], [500, 750, 800, 3000, 9000, 1000]])

    def counts(source, tools, *, missing):
        assert source == training and tools == small_bundle.BASE / "env/bin"
        observed.append(missing)
        return stats

    monkeypatch.setattr(small_pair, "training_counts", counts)
    monkeypatch.setattr(small_mmi, "packed", lambda *args, **kwargs: None)
    precision = small_bundle._precision("english", 296, 600, None, "paired")
    expected = codec.pack(
        fitted, 296, 600, gaussians=23, share=0.14, occupancy=stats[0], boundaries=stats[1]
    )
    for name in ("en", "zh", "tree"):
        payload = small_bundle._acoustic(
            name, original, fit, precision, gaussians=23, training=training
        )
        assert payload == expected and payload.startswith(b"GMC7")
    assert observed == [None, small_mmi.ZH_MISSING, None]
    assert "small_pair" not in small_bundle.MODULES
    (training / "final.alimdl").write_bytes(b"stale")
    with pytest.raises(ValueError, match="matching training"):
        small_bundle._acoustic("en", original, fit, precision, training=training)
