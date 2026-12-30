"""The tiny model regenerates the word ranks from its stored unigram table."""

import numpy as np
import pytest

from experiments.asr import small_en
from experiments.asr.test_small_en import WORDS, table


def test_implicit_ranks_preserve_stable_ties_and_bos():
    info = small_en._INFO.pack(4, 4, 4, 5, 4, 1, 4, 4)
    words = np.array([1, 2, 4, 5], "u2")
    scores = np.array([-3, -2, -60, -2], "f4")
    result = small_en._implicit_rank(info, words, scores)
    assert result.tolist() == [2, 4, 5, 1]
    assert scores[2] == -60


@pytest.mark.parametrize("ids", [[1, 3, 4], [1, 4, 4, 5], [1, 5]])
def test_word_rank_requires_both_boundaries(ids):
    info = small_en._INFO.pack(4, 4, 4, 5, 4, 1, 4, 4)
    with pytest.raises(ValueError, match="sentence boundary"):
        small_en._implicit_rank(info, np.array(ids, "u2"), np.zeros(len(ids)))


def test_implicit_roundtrip_with_no_source_or_rank_bytes(tmp_path):
    src = table(tmp_path)
    old = small_en.pack(src, tmp_path / "old", 20000, predictive=True)
    new = small_en.pack(src, tmp_path / "tiny", 20000, implicit=True)
    assert old.read_bytes()[:4] == b"EN4D"
    assert new.read_bytes()[:4] == b"EN4J"
    assert old.stat().st_size - new.stat().st_size == 8
    src.rename(tmp_path / "removed")
    for filename in [new, old]:
        work = filename.parent
        graph = work / "data/lang_books"
        graph.mkdir(parents=True)
        (graph / "words.txt").write_text(WORDS)
        path = small_en.unpack(work, work, None) / "G.carpa"
        _, states, index = small_en._read(path)
        _, ids, prob, child = small_en._children(states, index[[2, 4]])
        assert ids.tolist() == [2, 5, 2]
        assert prob.tolist() == [-2.0, -1.0, -1.25]
        _, _, _, child = small_en._children(states, child)
        _, ids, prob, _ = small_en._children(states, child)
        assert ids.tolist() == [5] and prob.tolist() == [-0.75]


def test_cascade_matches_explicit_two_pass_fit(tmp_path):
    source = table(tmp_path)
    first = small_en.pack(source, tmp_path / "first", 48_000_000, predictive=True)
    single = small_en.pack(source, tmp_path / "small", 20_000, cascade=True)
    books = tmp_path / "work/data/lang_books"
    books.mkdir(parents=True)
    (books / "words.txt").write_text(WORDS)
    # The manually staged pass reads the first pass's reconstructed costs.
    small_en.unpack(first.parent, tmp_path / "work", None)
    staged = small_en.pack(tmp_path / "work", tmp_path / "staged", 20_000, implicit=True)
    assert single.read_bytes() == staged.read_bytes()
    assert list(single.parent.iterdir()) == [single]
