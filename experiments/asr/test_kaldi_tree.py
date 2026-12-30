import fcntl
import subprocess
import sys

import pytest

from experiments.asr import kaldi_tree as tree


@pytest.fixture
def source(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    root = base / "scale/en"
    train = root / "data/train"
    train.mkdir(parents=True)
    (root / "train.sha256").write_text("f" * 64 + "\n")
    (root / "raw.ark").write_bytes(b"MFCC")
    for name in ("text", "utt2spk", "spk2utt", "wav.scp"):
        (train / name).write_text("A a\n")
    (train / "utt2dur").write_text("A 48781.3\n")
    for name in ("feats.scp", "cmvn.scp"):
        (train / name).write_text(f"A {root}/raw.ark:1\n")
    (train / "split3").mkdir()
    for name in ("lang", "lang_books", "lang_lm3", "lang_large"):
        original = base / "en/data" / name
        (original / "tmp").mkdir(parents=True)
        (original / "phones.txt").write_text("A 1\n")
        (root / "data" / name).symlink_to(original)
    ali = root / "exp/ali"
    ali.mkdir(parents=True)
    (ali / "num_jobs").write_text("3\n")
    (ali / "phones.txt").write_text("A 1\n")
    (ali / "cmvn_opts").write_text("\n")
    for file in ("ali.1.gz", "ali.2.gz", "ali.3.gz", "final.mdl", "trans.1", "fsts.1.gz"):
        (ali / file).write_bytes(b"old")
    monkeypatch.setattr(tree.kaldi_setup, "configure", lambda p, *args: (p / "path.sh").touch())
    return root


def test_workspace_shares_only_archives(source):
    base = source.parents[1]
    root = tree.workspace(base, "en")
    assert tree.workspace(base, "en") == root == base / "tree/en"
    assert not any(file.is_symlink() for file in root.rglob("*"))
    assert (root / "data/train/feats.scp").read_text() == f"A {source}/raw.ark:1\n"
    assert (root / "exp/ali/ali.3.gz").read_bytes() == b"old"
    for path in (
        "data/train/split3",
        "data/lang_books/tmp",
        "exp/ali/trans.1",
        "exp/ali/fsts.1.gz",
    ):
        assert not (root / path).exists()
    (source / "train.sha256").write_text("b" * 64)
    with pytest.raises(ValueError, match="Training set changed"):
        tree.workspace(base, "en")


def test_refuse_incomplete_alignment_or_aliased_destination(source):
    base = source.parents[1]
    (source / "exp/ali/ali.2.gz").write_bytes(b"")
    with pytest.raises(ValueError, match="Empty alignment"):
        tree.workspace(base, "en")
    assert not (base / "tree/en").exists()
    (base / "tree/en").symlink_to(source)
    with pytest.raises(ValueError, match="symlinked"):
        tree.workspace(base, "en")


def test_training_pipeline_with_stubbed_kaldi(source):
    root = tree.workspace(source.parents[1], "en")
    (root / "steps").mkdir()
    for name in ("train_lda_mllt", "align_fmllr", "train_sat"):
        script = root / "steps" / f"{name}.sh"
        script.write_text(
            """#!/usr/bin/env bash
echo "$0 $*" >> calls
for out in "$@"; do :; done
for file in tree final.mdl final.mat final.alimdl ali.{1,2,3}.gz trans.{1,2,3}; do
    echo new > "$out/$file"
done
"""
        )
        script.chmod(0o755)
    tree.train(root, nj=1)
    tree.train(root, nj=2)
    lda, align, sat = (root / "calls").read_text().splitlines()
    for call in (lda, sat):
        assert "--train-tree true" in call and "--context-width=3 --central-position=1" in call
        assert "run.pl --max-jobs-run 1" in call
    assert "2200 16000 data/train data/lang exp/ali" in lda
    assert "--nj 3 --use-graphs true data/train data/lang exp/tri2" in align
    assert "2600 24000 data/train data/lang exp/tri2_ali" in sat
    assert (root / "exp/sat/.complete").read_bytes() == (source / "train.sha256").read_bytes()
    with pytest.raises(subprocess.CalledProcessError):
        tree.train(root, sat=(3500, 50000))


def test_graph_order_and_protection(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    (root / "exp/sat").mkdir(parents=True)
    (root / "train.sha256").write_text("1\n")
    (root / "exp/sat/.complete").write_text("1\n")
    calls = []
    monkeypatch.setattr(tree.kaldi_recipe, "run", lambda *args: calls.append(args[2:]))
    tree.graph(root, "en")
    tree.graph(root, "zh")
    assert calls == [
        ("data/lang_books", "exp/sat", "exp/sat/graph_direct"),
        ("data/lang_dense", "exp/sat", "exp/sat/graph_direct"),
        ("data/lang_lm3", "exp/sat", "exp/sat/graph_lm3"),
        ("data/lang_words", "exp/sat", "exp/sat/graph_words"),
    ]
    (root / "data").mkdir()
    (root / "data/lang_books").symlink_to(root / "upstream")
    with pytest.raises(ValueError, match="symlink"):
        tree.graph(root, "en")


def test_scaled_budgets():
    assert tree.sizes(90)[1] == (3500, 50000)
    assert tree.sizes(150)[1] == (4200, 65000)
    with pytest.raises(ValueError):
        tree.sizes(0)


def test_parallel_languages_keep_original_english_lock(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(tree, "workspace", lambda base, lang, *args: lang)
    monkeypatch.setattr(tree, "train", lambda lang, *args: calls.append(lang))

    def run(lang, stage):
        monkeypatch.setattr(sys, "argv", ["kaldi_tree", lang, stage, "--base", str(tmp_path)])
        tree.main()

    with (tmp_path / ".tree.lock").open("a") as old:
        fcntl.flock(old, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            run("en", "train")
        run("zh", "train")
    assert calls == ["zh"]
    assert not (tmp_path / ".tree-graph.lock").exists()

    def check_graph_lock(*args):
        with (tmp_path / ".tree-graph.lock").open("a") as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    monkeypatch.setattr(tree, "graph", check_graph_lock)
    for lang in ("en", "zh"):
        run(lang, "graph")
