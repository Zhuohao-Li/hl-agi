"""Check ARPA restriction without an external model or Kaldi installation."""

import gzip

import pytest

from experiments.asr import kaldi_books

SOURCE = r"""
\data\
ngram 1=8
ngram 2=8
ngram 3=3

\1-grams:
-2 </s>
-99 <s> -0.9
-3 <UNK> -0.02
-1 DON'T -0.33
-2 LOOK
-4 OTHER
-4 <eps>
-4 #0

\2-grams:
-0.1 <s> DON'T -0.7
-0.2 DON'T LOOK -0.03
-0.4 LOOK </s>
-0.3 DON'T OTHER
-0.6 OTHER LOOK
-0.7 LOOK <s>
-0.7 </s> LOOK
-0.7 <s> </s>

\3-grams:
-0.05 <s> DON'T LOOK
-0.04 DON'T LOOK </s>
-0.4 OTHER DON'T LOOK

\end\
"""
VOCAB = {"<unk>", "don't", "look", "<eps>", "#0"}


def test_exact_probabilities_backoffs_and_boundaries():
    result = kaldi_books.restrict(SOURCE.splitlines(), VOCAB)
    expected = r"""
\data\
ngram 1=5
ngram 2=3
ngram 3=2
\1-grams:
-2 </s>
-99 <s> -0.9
-3 <unk> -0.02
-1 don't -0.33
-2 look
\2-grams:
-0.1 <s> don't -0.7
-0.2 don't look -0.03
-0.4 look </s>
\3-grams:
-0.05 <s> don't look
-0.04 don't look </s>
\end\
"""
    assert result.split() == expected.split()


def test_bigram_first_pass_keeps_only_unigram_backoffs(tmp_path, monkeypatch):
    archive = tmp_path / "model.gz"
    archive.write_bytes(gzip.compress(SOURCE.encode()))
    monkeypatch.setattr(kaldi_books.arpa, "prepare", lambda: archive)
    folder = tmp_path / "data/local/dict"
    folder.mkdir(parents=True)
    (folder / "lexicon.txt").write_text("<unk> SPN\ndon't D OW N T\nlook L UH K\n")
    full = kaldi_books.build(tmp_path)
    small = kaldi_books.build(tmp_path, order=2)
    assert full.name == "books.arpa" and small.name == "books2.arpa"
    assert "ngram 3=2" in full.read_text()
    lines = small.read_text().splitlines()
    assert "ngram 2=3" in lines and not any("3-grams" in line for line in lines)
    assert "-0.1\t<s> don't" in lines and "-1\tdon't\t-0.33" in lines


def test_reject_truncated_or_ambiguous_data():
    with pytest.raises(ValueError, match="end marker"):
        kaldi_books.restrict(SOURCE.splitlines()[:-1], VOCAB)
    with pytest.raises(ValueError, match="Duplicate"):
        kaldi_books.restrict(SOURCE.replace("OTHER", "look").splitlines(), VOCAB)
    with pytest.raises(ValueError, match="boundaries"):
        kaldi_books.restrict(SOURCE.splitlines(), {"look"})
    with pytest.raises(ValueError, match="order"):
        kaldi_books.restrict([], VOCAB, 1)
