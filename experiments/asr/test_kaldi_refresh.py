from pathlib import Path

import pytest

from experiments.asr import kaldi_refresh as kr


def test_warm_workspace_keeps_seed_and_training_separate(tmp_path, monkeypatch):
    for name in ("exp/sat", "data/lang", "data/lang_words", "data/lang_lm3", "data/lang_dense"):
        (tmp_path / "zh" / name).mkdir(parents=True)
    monkeypatch.setattr(kr.kaldi_setup, "configure", lambda *args: None)
    root = kr.workspace(tmp_path, "zh")
    assert kr.workspace(tmp_path, "zh") == root
    assert (root / "exp/seed").resolve() == tmp_path / "zh/exp/sat"
    assert not (root / "data/train").exists()
    assert not (root / "exp/sat").exists()
    assert not (root / "data/dev").exists()
    with pytest.raises(ValueError, match="Refusing"):
        kr.link(tmp_path / "zh/data/lang", root / "exp/seed")


def test_train_only_alignment_and_private_refresh(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(kr.kaldi_recipe, "run", lambda *args: calls.append(args))
    kr.align(tmp_path, 5)
    kr.fit(tmp_path)
    assert calls[0][-4:] == ("data/train", "data/lang", "exp/seed", "exp/ali")
    assert calls[1] == (tmp_path, "bash", Path(kr.__file__).with_suffix(".sh"))


def test_larger_realignments_require_a_finished_distinct_seed(tmp_path, monkeypatch):
    source = tmp_path / "scale/zh"
    for name in ("exp/sat", "data/lang", "data/lang_words", "data/lang_lm3", "data/lang_dense"):
        (source / name).mkdir(parents=True)
    (source / "train.sha256").write_text("hash")
    marker = source / "exp/sat/.complete"
    marker.write_text("partial")
    monkeypatch.setattr(kr.kaldi_setup, "configure", lambda *args: None)
    with pytest.raises(ValueError, match="complete"):
        kr.workspace(tmp_path, "zh", "wide", from_scale=True)
    marker.write_text("hash")
    with pytest.raises(ValueError, match="separate"):
        kr.workspace(tmp_path, "zh", "scale", from_scale=True)
    root = kr.workspace(tmp_path, "zh", "wide", from_scale=True)
    assert (root / "exp/seed").resolve() == source / "exp/sat"
    calls = []
    monkeypatch.setattr(kr.kaldi_recipe, "run", lambda *args: calls.append(args))
    kr.fit(root, gaussians=48000)
    assert calls[0][-1] == "48000"
