"""Exercise the compact boosted-MMI boundary without a Kaldi installation."""

import gzip
import shutil

import pytest

from experiments.asr import small_mmi as mmi
from experiments.asr.test_small_acoustic import _model


def test_narrow_search_retains_updates_and_isolation():
    original = mmi.SCRIPT.read_text()
    narrow = mmi.recipe(original)
    assert "--beam 8 --lattice-beam 4 --max-active 1250" in narrow
    assert "--boost 0.05 --num-iters 4" in narrow
    assert "cp -RL data/lang" in narrow
    assert "cmp train.sha256" in narrow
    with pytest.raises(ValueError, match="Unexpected"):
        mmi.recipe(narrow)


def test_preflight_checks_each_utterance_and_frame(tmp_path, monkeypatch):
    subset = tmp_path / "data/train/split1/1"
    subset.mkdir(parents=True)
    sat = tmp_path / "exp/sat"
    sat.mkdir(parents=True)
    (sat / "num_jobs").write_text("1\n")
    (sat / "trans.1").write_bytes(b"transform")
    (sat / "ali.1.gz").write_bytes(gzip.compress(b"a 1 2 3\nb 4 5\n"))
    archive = tmp_path / "data.ark"
    archive.write_bytes(b"data")
    for name in ("feats.scp", "cmvn.scp"):
        (subset / name).write_text(f"a {archive}:1\nb {archive}:3\n")
    for name in ("text", "feats.scp", "utt2spk"):
        (tmp_path / "data/train" / name).write_text("a A\nb B\n")

    def read(args, *, input=None):
        if args[0].name == "feat-to-len":
            return b"a 3\nb 2\n"
        assert args[0].name == "copy-int-vector"
        return input

    monkeypatch.setattr(mmi.subprocess, "check_output", read)
    assert mmi._check_alignments(tmp_path, tmp_path) == (1, 2, 5)
    (sat / "ali.1.gz").write_bytes(gzip.compress(b"a 1 2\nb 3 4 5\n"))
    with pytest.raises(ValueError, match="Alignment mismatch"):
        mmi._check_alignments(tmp_path, tmp_path)


@pytest.fixture
def training(tmp_path, monkeypatch):
    sat = tmp_path / "exp/sat"
    sat.mkdir(parents=True)
    for name in (".complete", "tree", "final.mat", "cmvn_opts", "splice_opts"):
        (sat / name).write_text(name)
    (sat / "final.alimdl").write_bytes(_model(-0.13))
    (sat / "final.mdl").write_bytes(_model(0.1))
    model = tmp_path / "exp/mmi"
    shutil.copytree(sat, model)
    (model / "final.mdl").write_bytes(_model(0.2).replace(b"test", b"rounded"))

    def convert(args, *, check):
        assert args[0].name == "gmm-copy" and args[1] == "--binary=true" and check
        shutil.copyfile(args[-2], args[-1])

    monkeypatch.setattr(mmi.subprocess, "check_output", lambda args: b"same")
    monkeypatch.setattr(mmi.subprocess, "run", convert)
    return sat, model


def test_export_keeps_original_transition_bytes_and_only_updates_gmm(tmp_path, training):
    sat, _ = training
    data = mmi.export(tmp_path, tmp_path)
    assert mmi.packed(tmp_path, sat) == data
    exported = tmp_path / "export/exp/sat"
    assert (exported / "final.mdl").read_bytes() == _model(0.2)
    assert (sat / "final.mdl").read_bytes() == _model(0.1)
    assert (exported / "final.alimdl").read_bytes() == _model(-0.13)
    with pytest.raises(FileExistsError):
        mmi.export(tmp_path, tmp_path)
    (sat / "final.alimdl").write_bytes(_model(0.3))
    with pytest.raises(ValueError, match="alignment"):
        mmi.packed(tmp_path, sat)


def test_different_transitions_or_tree_never_export(tmp_path, training, monkeypatch):
    sat, model = training
    monkeypatch.setattr(mmi.subprocess, "check_output", lambda args: args[2].read_bytes())
    with pytest.raises(ValueError, match="transitions"):
        mmi.export(tmp_path, tmp_path)
    (model / "tree").write_bytes(b"different")
    with pytest.raises(ValueError, match="tree"):
        mmi.export(tmp_path, tmp_path)
    assert not (tmp_path / "en.sat").exists()
    assert (sat / "tree").read_bytes() == b"tree"
