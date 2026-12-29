"""Exercise the streaming filter and exact LM replacement on tiny synthetic files."""

import gzip
import shutil
from hashlib import file_digest

import pytest

from experiments.asr import kaldi_full

WORDS = "<eps> 0\n<unk> 1\ncat 2\n#0 3\n<s> 4\n</s> 5\n"
ARPA = r"""\data\
ngram 1=5
ngram 2=5
ngram 3=2
ngram 4=2

\1-grams:
-1 <s>
-1 </s>
-2 <UNK>
-2 CAT -0.5
-2 DOG
\2-grams:
-1 <s> CAT
-1 CAT CAT
-1 CAT </s>
-1 CAT DOG
-1 <s> </s>
\3-grams:
-1 <s> CAT CAT -0.2
-1 CAT CAT </s>
\4-grams:
-0.3 <s> CAT CAT </s>
-1 <s> CAT CAT DOG
\end\
"""


@pytest.fixture
def recipe(tmp_path):
    for name in ("data/lang", "data/lang_books", "exp/sat/graph_direct"):
        folder = tmp_path / name
        folder.mkdir(parents=True)
        (folder / "words.txt").write_text(WORDS)
    (tmp_path / "path.sh").write_text(
        """
arpa-to-const-arpa() {
  test "$1 $2 $3" = '--bos-symbol=4 --eos-symbol=5 --unk-symbol=1'
  cp "$4" "$5"
}
fstproject() {
  test "$1" = '--project_type=output'
  cp "$2" "$3"
}
lattice-lmrescore() {
  test "$1" = '--lm-scale=-1.0' && test "$(cat "$3")" = old || return 1
  sed 's/old/removed/'
}
lattice-lmrescore-const-arpa() {
  test "$1" = '--lm-scale=1.0' && test "$(cat "$3")" = full || return 1
  sed 's/removed/full/'
}
"""
    )
    return tmp_path


@pytest.mark.skipif(not shutil.which("c++"), reason="needs a C++17 compiler")
@pytest.mark.parametrize("order", [3, 4])
def test_stream_maps_words_and_preserves_lower_order_backoffs(recipe, monkeypatch, order):
    source = ARPA
    if order == 3:
        source = source.replace("ngram 4=2\n", "").split(r"\4-grams:")[0] + "\\end\\\n"
    archive = recipe / f"{order}-gram.arpa.gz"
    archive.write_bytes(gzip.compress(source.encode()))
    with archive.open("rb") as stream:
        monkeypatch.setitem(
            kaldi_full.CHECKSUMS, archive.name, file_digest(stream, "md5").hexdigest()
        )
    target = kaldi_full.build(recipe, archive)
    assert target == recipe / "data/lang_full"
    text = (target / "G.carpa").read_text()
    assert (target / "words.txt").read_text() == WORDS
    assert "ngram 1=4" in text and "ngram 2=3" in text and "ngram 3=2" in text
    assert "-2\t2\t-0.5" in text
    assert ("-1\t4 2 2\t-0.2" in text) == (order == 4)
    assert ("-0.3\t4 2 2 5" in text) == (order == 4)
    assert "DOG" not in text


def test_reject_invalid_local_archive(recipe):
    archive = recipe / "4-gram.arpa.gz"
    archive.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        kaldi_full.build(recipe, archive)


def test_rescore_from_direct_without_references(recipe):
    lm = recipe / "data/lang_full"
    lm.mkdir()
    (lm / "words.txt").write_text(WORDS)
    (lm / "G.carpa").write_text("full")
    (recipe / "data/lang_books/G.fst").write_text("old")
    src = recipe / "exp/sat/decode_direct_dev"
    src.mkdir()
    (src / "num_jobs").write_text("2")
    for i in (1, 2):
        (src / f"lat.{i}.gz").write_bytes(gzip.compress(f"utt{i} old\n".encode()))
    target = kaldi_full.rescore(recipe, "dev")
    assert target == recipe / "exp/sat/decode_full_dev"
    assert (target / "num_jobs").read_text().strip() == "2"
    for i in (1, 2):
        assert gzip.decompress((target / f"lat.{i}.gz").read_bytes()) == f"utt{i} full\n".encode()
    (lm / "words.txt").write_text("changed 1\n")
    with pytest.raises(ValueError, match="word IDs"):
        kaldi_full.rescore(recipe, "dev")
    with pytest.raises(ValueError, match="simple"):
        kaldi_full.rescore(recipe, "../dev")
