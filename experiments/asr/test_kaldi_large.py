"""Compile a tiny trigram and switch lattice sources without audio or references."""

import gzip
from hashlib import sha256

import pytest

from experiments.asr import kaldi_large

ARPA = rb"""
\data\
ngram 1=4
ngram 2=3
ngram 3=2
\1-grams:
-1 <s>
-1 </s>
-2 CAT
-2 DOG
\2-grams:
-1 <s> CAT
-1 CAT </s>
-1 DOG CAT
\3-grams:
-1 <s> CAT </s>
-1 DOG CAT </s>
\end\
"""


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    model = tmp_path / "input.gz"
    model.write_bytes(gzip.compress(ARPA))
    monkeypatch.setattr(kaldi_large, "FILE", model)
    monkeypatch.setattr(kaldi_large, "SHA256", sha256(model.read_bytes()).hexdigest())
    for name in (
        "data/lang",
        "data/lang_books",
        "data/lang_lm3",
        "exp/sat/graph_direct",
        "exp/sat/graph_lm3",
    ):
        folder = tmp_path / name
        folder.mkdir(parents=True)
        (folder / "words.txt").write_text("<eps> 0\ncat 1\n#0 2\n<s> 3\n</s> 4\n")
    lexicon = tmp_path / "data/local/dict"
    lexicon.mkdir(parents=True)
    (lexicon / "lexicon.txt").write_text("cat K AE T\n")
    (tmp_path / "path.sh").write_text('export PATH="$PWD/steps:$PATH"\n')
    steps = tmp_path / "steps"
    steps.mkdir()
    compiler = steps / "arpa2fst"
    compiler.write_text(
        """#!/bin/bash
set -e
test "$1" = "--disambig-symbol=#0"
test "$2" = "--read-symbol-table=data/lang_large/words.txt"
cp "$3" "$4"
"""
    )
    compiler.chmod(0o755)
    rescorer = steps / "lmrescore.sh"
    rescorer.write_text(
        """#!/bin/bash
set -e
echo "$*" > options
shift 6
mkdir -p "$5"
cp "$4/num_jobs" "$4"/lat.*.gz "$5/"
"""
    )
    rescorer.chmod(0o755)
    return tmp_path


def test_restriction_and_hash_check(recipe):
    directory = kaldi_large.build(recipe)
    assert directory == recipe / "data/lang_large"
    assert (directory / "words.txt").read_bytes() == (recipe / "data/lang/words.txt").read_bytes()
    text = (directory / "G.fst").read_text()
    assert "ngram 3=1" in text and "<s> cat </s>" in text and "dog" not in text
    kaldi_large.FILE.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        kaldi_large.build(recipe)
    assert (directory / "G.fst").read_text() == text


@pytest.mark.parametrize(
    ("source", "old", "name"), [("direct", "books", "large_direct"), ("lm3", "lm3", "large")]
)
def test_replace_only_the_source_language_model(recipe, source, old, name):
    kaldi_large.main(["--root", str(recipe)])
    src = recipe / f"exp/sat/decode_{source}_dev"
    src.mkdir()
    (src / "num_jobs").write_text("2")
    for i in (1, 2):
        (src / f"lat.{i}.gz").write_bytes(gzip.compress(b"lattice"))
    output = kaldi_large.rescore(recipe, "dev", source)
    assert output == recipe / f"exp/sat/decode_{name}_dev"
    assert (recipe / "options").read_text().strip() == (
        f"--mode 5 --skip-scoring true --cmd run.pl data/lang_{old} data/lang_large "
        f"data/dev exp/sat/decode_{source}_dev exp/sat/decode_{name}_dev"
    )
    assert len(list(output.glob("lat.*.gz"))) == 2
    (recipe / f"exp/sat/graph_{source}/words.txt").write_text("other 1\n")
    with pytest.raises(ValueError, match="word IDs"):
        kaldi_large.rescore(recipe, "dev", source)


def test_reject_invalid_source_and_split(tmp_path):
    with pytest.raises(ValueError, match="direct"):
        kaldi_large.rescore(tmp_path, "dev", "other")
    with pytest.raises(ValueError, match="split"):
        kaldi_large.rescore(tmp_path, "../dev")
