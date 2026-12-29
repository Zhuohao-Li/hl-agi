from types import SimpleNamespace

import numpy as np
import pytest

from experiments.asr import english_words


@pytest.fixture
def model(monkeypatch):
    # Phone IDs deliberately differ from alphabetical order. "back" and
    # "cab" can be read with known phones even though both are new spellings.
    phones = {
        "cat": ("K", "AE", "T"),
        "bat": ("B", "AE", "T"),
        "back": ("B", "AE", "K"),
        "cab": ("K", "AE", "B"),
        "bag": ("B", "AE", "G"),
    }
    monkeypatch.setattr(english_words, "lexicon", lambda words, lang: phones)
    return SimpleNamespace(lang="en", entries=[("cat", (0, 1, 2), 2), ("bat", (3, 1, 2), 9)])


def test_new_words_use_frozen_phone_paths_and_transcript_counts(model):
    texts = ["cab cat back", "cat back", "bag bag bag", "unknown unknown unknown"]
    lex = english_words.english(model, iter(texts), limit=2)
    assert lex.spelling[:2] == [("back",), ("cat",)]
    assert lex.words[0] == (10, 11, 12, 4, 5, 6, 1, 2, 3)
    np.testing.assert_allclose(lex.penalty[:2], -4 + 9 * np.log(2))
    assert model.entries == [("cat", (0, 1, 2), 2), ("bat", (3, 1, 2), 9)]


def test_pairs_stay_within_utterances_and_do_not_jump_unknown_words(model):
    texts = ["cat back", "bat", "cat unknown bat"] * 100
    lex = english_words.english(model, texts)
    assert lex.spelling == [("back",), ("bat",), ("cat",), ("cat", "back")]
    assert lex.words[-1] == lex.words[2] + lex.words[0]
    tied = english_words.english(model, ["cab back"], limit=1)
    assert tied.spelling == [("back",)]


def test_missing_vocabulary_or_conflicting_phone_ids(model):
    with pytest.raises(ValueError, match="No training words"):
        english_words.english(model, ["unknown bag"])
    with pytest.raises(ValueError, match="limit"):
        english_words.english(model, ["cat"], limit=0)
    model.entries.append(("cab", (2, 1, 3), 1))
    with pytest.raises(ValueError, match="disagree"):
        english_words.english(model, ["cat"])
