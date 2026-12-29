"""Exercise the Kaldi rescoring recipe on synthetic shards without a speech corpus."""

import gzip

import pytest

from experiments.asr.kaldi_decode import decode
from experiments.asr.kaldi_rescore import rescore


@pytest.fixture
def recipe(tmp_path):
    for directory in ("data/lang_lm3", "data/lang_books", "data/lang_dense", "exp/sat/graph_lm3"):
        path = tmp_path / directory
        path.mkdir(parents=True)
        (path / "words.txt").write_bytes(b"<eps> 0\ncat 1\ndog 2\n#0 3\n")
    source = tmp_path / "exp/sat/decode_lm3_dev"
    source.mkdir()
    (source / "num_jobs").write_text("2\n")
    for job in (1, 2):
        (source / f"lat.{job}.gz").write_bytes(gzip.compress(f"utt-{job} {job}\n".encode()))
    (tmp_path / "path.sh").write_text(
        """
export KALDI_LOADED=yes
lattice-scale() { cat; }
lattice-add-penalty() { cat; }
lattice-best-path() { cat; }
"""
    )
    script = tmp_path / "steps/lmrescore.sh"
    script.parent.mkdir()
    script.write_text(
        """#!/bin/bash
set -e
test "$KALDI_LOADED" = yes
echo "$*" > options
shift 6
mkdir -p "$5"
cp "$4/num_jobs" "$4"/lat.*.gz "$5/"
"""
    )
    script.chmod(0o755)
    return tmp_path


def test_mode_five_writes_reusable_shards(recipe):
    target = rescore(recipe, "sat", "dev")
    assert target == recipe / "exp/sat/decode_books_dev"
    assert (recipe / "options").read_text().strip() == (
        "--mode 5 --skip-scoring true --cmd run.pl data/lang_lm3 data/lang_books "
        "data/dev exp/sat/decode_lm3_dev exp/sat/decode_books_dev"
    )
    ids = decode(recipe, "sat", "books", "dev", reuse=True)
    assert ids.read_text() == "utt-1 1\nutt-2 2\n"


def test_dense_rescores_only_the_selected_model(recipe):
    target = rescore(recipe, "sat", "dev", lm="dense")
    assert target == recipe / "exp/sat/decode_dense_dev"
    assert (recipe / "options").read_text().split()[-5:] == [
        "data/lang_lm3",
        "data/lang_dense",
        "data/dev",
        "exp/sat/decode_lm3_dev",
        "exp/sat/decode_dense_dev",
    ]
    assert not (recipe / "exp/sat/decode_books_dev").exists()
    with pytest.raises(ValueError, match="rescoring"):
        rescore(recipe, "sat", "dev", lm="lm3")


@pytest.mark.parametrize("directory", ["data/lang_lm3", "data/lang_books", "exp/sat/graph_lm3"])
def test_reject_changed_word_ids_before_kaldi(recipe, directory):
    (recipe / directory / "words.txt").write_bytes(b"<eps> 0\ncat 2\ndog 1\n#0 3\n")
    with pytest.raises(ValueError, match="words.txt"):
        rescore(recipe, "sat", "dev")
    assert not (recipe / "options").exists()


def test_incomplete_output(recipe):
    (recipe / "exp/sat/decode_lm3_dev/lat.2.gz").write_bytes(b"")
    with pytest.raises(ValueError, match="Incomplete"):
        rescore(recipe, "sat", "dev")
