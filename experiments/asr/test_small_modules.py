"""Check optional deployment modules using artificial headers only."""

import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from experiments.asr import small_bundle


def _asset(folder, name, data=b""):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.mark.parametrize(
    "format_,expected",
    [
        (b"GMC4", {"small_lattice", "small_centroids"}),
        (b"GMC5", {"small_lattice", "small_centroids"}),
        (b"GMC6", {"small_lattice", "small_centroids"}),
        (b"GMC7", {"small_lattice", "small_centroids"}),
        (b"GMC3", {"small_centroids"}),
        (b"PRD2", {"small_fidelity"}),
        (b"PRD3", {"small_fidelity"}),
        (b"PRD1", {"small_fidelity"}),
        (b"BZh9", set()),
        (b"x@", set()),
        (b"NEXT", {"small_fidelity", "small_lattice", "small_centroids"}),
    ],
)
def test_acoustic_runtime_modules(tmp_path, format_, expected):
    _asset(tmp_path, "acoustic/en.sat", format_)
    _asset(tmp_path, "acoustic/zh.sat", b"BZh9")
    acoustic = {"small_fidelity", "small_lattice", "small_centroids"}
    assert acoustic.intersection(small_bundle._runtime_modules(tmp_path)) == expected
    _asset(tmp_path, "acoustic/tree.sat", b"PRD1")
    assert acoustic.intersection(small_bundle._runtime_modules(tmp_path)) == expected | {
        "small_fidelity"
    }


@pytest.mark.parametrize(
    "stream,expected",
    [
        (None, set()),
        (b"\xfd7zXZ\0", {"small_context"}),
        (b"CTX4", {"small_context", "small_extended"}),
        (b"CTX5", {"small_context", "small_extended", "small_compact_context"}),
        (b"new", {"small_context", "small_extended", "small_compact_context"}),
    ],
)
def test_context_runtime_modules(tmp_path, stream, expected):
    if stream:
        _asset(tmp_path, "en_graph/context.xz", b"CTX2" + bytes(32) + stream)
    context = {"small_context", "small_extended", "small_compact_context"}
    assert context.intersection(small_bundle._runtime_modules(tmp_path)) == expected


@pytest.mark.parametrize("tiny", [True, False])
def test_zip_imports_without_training_checkout(tmp_path, tiny):
    folder = tmp_path / "assets"
    _asset(folder, "en_graph/calibrate", b"single\n")
    _asset(folder, "en_lm/english.lm", b"EN4J" if tiny else b"EN4D")
    _asset(folder, "acoustic/en.sat", b"GMC4" if tiny else b"PRD2")
    _asset(folder, "acoustic/zh.sat", b"GMC4" if tiny else b"PRD2")
    if tiny:
        _asset(folder, "en_graph/tri.bin")
        _asset(folder, "en_graph/special.bin")
        _asset(folder, "zh_lm/prior.xz")
    else:
        _asset(folder, "acoustic/tree.sat", b"PRD2")
        _asset(folder, "en_graph/syntax.bin")
        _asset(folder, "en_graph/context.xz", b"CTX2" + bytes(32) + b"CTX5")
    app = tmp_path / "empty.pyz"
    sizes = small_bundle._write(app, folder)
    assert sizes.total() == app.stat().st_size
    with ZipFile(app) as z:
        deployed = {Path(n).stem for n in z.namelist() if n.startswith("experiments/asr/")}
    assert "kaldi_causal" not in deployed
    assert {"kaldi_calibration", "small_en_entropy"} <= deployed
    assert ("kaldi_tiny" in deployed) == ("small_lattice" in deployed) == tiny
    assert ("small_zh_prior" in deployed) == ("small_centroids" in deployed) == tiny
    assert ("small_fidelity" in deployed) == ("small_extended" in deployed) != tiny
    assert "kaldi_syntax" in deployed
    assert ("small_compact_context" in deployed) != tiny
    probe = """
import importlib,sys
sys.path.insert(0,sys.argv[1])
for item in sys.argv[2:]:
    module = importlib.import_module('experiments.asr.'+item)
    assert module.__file__.startswith(sys.argv[1])
"""
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(app), *sorted(deployed - {"__init__"})],
        check=True,
        cwd=tmp_path,
    )


def test_plain_lm(tmp_path):
    _asset(tmp_path, "en_lm/english.lm", b"EN4B")
    names = set(small_bundle._runtime_modules(tmp_path))
    assert names.isdisjoint({"kaldi_syntax", "kaldi_calibration", "kaldi_tiny", "small_en_entropy"})
