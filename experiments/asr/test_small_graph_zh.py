"""Mandarin graph seeds preserve unpruned Kneser–Ney weights and token IDs."""

import pytest

from experiments.asr import kaldi_lm, mandarin_text
from experiments.asr import small_graph_zh as graph


@pytest.mark.parametrize("unknown", ["你", "外"])
def test_rebuild_from_counts(tmp_path, monkeypatch, unknown):
    words = ["<eps>", "<unk>", "你", "好", "吗", "#0", "<s>", "</s>"]
    (tmp_path / "words.txt").write_text("".join(f"{w} {i}\n" for i, w in enumerate(words)))
    texts = ["你好", "好吗", "你", "你好", "你好！", "好吗你", unknown, " "]
    monkeypatch.setattr(mandarin_text, "sentences", lambda: texts)
    seed = graph.encode(tmp_path)
    original = kaldi_lm._estimate("zh", texts, {w: w for w in words}, 3, 1, 1)
    texts.reverse()
    assert seed == graph.encode(tmp_path)
    texts.clear()
    assert graph._grammar(seed, words) == original


def test_invalid_seed(tmp_path):
    (tmp_path / "words.txt").write_text("<s> 0\n</s> 1\n<unk> 3\n")
    with pytest.raises(ValueError, match="dictionary"):
        graph.encode(tmp_path)
    for bad in (b"", b"x", bytes(8), b"\xff" * 8):
        with pytest.raises(ValueError, match="trigram"):
            graph._grammar(bad, ["<s>", "</s>", "<unk>"])
