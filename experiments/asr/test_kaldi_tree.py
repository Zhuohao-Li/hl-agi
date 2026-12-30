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


def stub_kaldi(root):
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


def test_training_pipeline_with_stubbed_kaldi(source):
    root = tree.workspace(source.parents[1], "en")
    stub_kaldi(root)
    tree.train(root, nj=1)
    tree.train(root, nj=2)
    lda, align, sat = (root / "calls").read_text().splitlines()
    for call in (lda, sat):
        assert "--train-tree true" in call and "--context-width=3 --central-position=1" in call
        assert "run.pl --max-jobs-run 1" in call
    assert "2200 16000 data/train data/lang exp/ali" in lda
    assert "--num-iters 24 --max-iter-inc 16 --realign-iters 7 14 20" in lda
    assert "--nj 3 --use-graphs true data/train data/lang exp/tri2" in align
    assert "2600 24000 data/train data/lang exp/tri2_ali" in sat
    assert "--num-iters 25 --max-iter-inc 18 --realign-iters 7 14 21" in sat
    assert (root / "exp/budgets").read_text() == "2200 16000 2600 24000\n"
    assert (root / "exp/sat/.complete").read_bytes() == (source / "train.sha256").read_bytes()
    with pytest.raises(subprocess.CalledProcessError):
        tree.train(root, sat=(3500, 50000))


def test_large_two_stage_schedule_and_retry(source):
    root = tree.workspace(source.parents[1], "en", name="deep")
    stub_kaldi(root)
    duration = root / "data/train/utt2dur"
    duration.write_text("A 216000\n")  # Exactly 60 hours.
    tree.train(root, nj=9)
    tree.train(root, nj=3)
    lda, align, sat = (root / "calls").read_text().splitlines()
    assert "--num-iters 16 --max-iter-inc 10 --mllt-iters 2 5 9 --realign-iters 6 12" in lda
    assert "--use-graphs true" in align
    assert "--num-iters 18 --max-iter-inc 12 --fmllr-iters 2 5 10 --realign-iters 6 13" in sat
    assert (root / "exp/sat/budgets").read_text() == "3000 35000 3500 50000 short-v1\n"
    # Identical tree sizes still cannot resume across different schedules.
    duration.write_text("A 215999\n")
    with pytest.raises(subprocess.CalledProcessError):
        tree.train(root, lda=(3000, 35000), sat=(3500, 50000))


def test_sat_only_from_corpus(source, monkeypatch):
    base = source.parents[1]
    corpus = base / "corpus/zh"
    corpus.parent.mkdir()
    source.rename(corpus)
    for name in ("lang_words", "lang_dense"):
        (corpus / "data" / name).symlink_to(corpus / "data/lang")
    for name in ("feats.scp", "cmvn.scp"):
        (corpus / "data/train" / name).write_text(f"A {corpus}/raw.ark:1\n")
    (corpus / "data/train/utt2dur").write_text("A 540000\n")
    for name in ("final.mat", "splice_opts", "trans.2", "trans.3"):
        (corpus / "exp/ali" / name).write_bytes(b"input")
    args = [
        "kaldi_tree",
        "zh",
        "prepare",
        "--source",
        "corpus",
        "--name",
        "context",
        "--sat-only",
        "--nj",
        "2",
    ]
    monkeypatch.setattr(sys, "argv", [*args, "--base", str(base)])
    tree.main()
    root = base / "context/zh"
    assert (root / "exp/ali/trans.3").read_bytes() == b"input"
    assert not (root / "exp/ali/fsts.1.gz").exists()
    stub_kaldi(root)
    sys.argv[2] = "train"
    tree.main()
    (call,) = (root / "calls").read_text().splitlines()
    assert "train_sat.sh" in call and "--train-tree true" in call
    assert "--num-iters 17 --max-iter-inc 11 --realign-iters 6 13 --fmllr-iters 3 8 12" in call
    assert "4200 65000 data/train data/lang exp/ali" in call
    assert (root / "exp/sat/budgets").read_text() == "4200 65000\n"
    with pytest.raises(ValueError, match="mode"):
        tree.workspace(base, "zh", "corpus", "context")
    with pytest.raises(ValueError, match="--lda"):
        tree.train(root, lda=(100, 200))


def test_large_sat_schedule_and_budget_stamp(source):
    base = source.parents[1]
    for name in ("final.mat", "splice_opts", "trans.2", "trans.3"):
        (source / "exp/ali" / name).write_bytes(b"input")
    (source / "data/train/utt2dur").write_text("A 1656000\n")
    root = tree.workspace(base, "en", sat_only=True)
    stub_kaldi(root)
    tree.train(root, sat=(5000, 100000))
    (call,) = (root / "calls").read_text().splitlines()
    assert "--num-iters 26 --max-iter-inc 19 --realign-iters 7 14 21" in call
    assert "--fmllr-iters 3 6 12 18" in call
    assert (root / "exp/sat/budgets").read_text() == "5000 100000 large-sat-v1\n"


def test_sat_only_requires_all_transforms_and_separate_workspace(source):
    base = source.parents[1]
    tree.workspace(base, "en")
    with pytest.raises(ValueError, match="mode"):
        tree.workspace(base, "en", sat_only=True)
    for name in ("final.mat", "splice_opts", "trans.2"):
        (source / "exp/ali" / name).write_bytes(b"input")
    with pytest.raises(FileNotFoundError, match="trans.3"):
        tree.workspace(base, "en", name="context", sat_only=True)
    assert not (base / "context/en").exists()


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
