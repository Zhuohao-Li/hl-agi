import math

import pytest

from experiments.asr.arpa import Associations, Combined, extract
from experiments.asr.rescore import rescore

LABELS = ["a", "cold", "tea", "the"]
MODEL = r"""
\data\
ngram 1=6
ngram 2=3
ngram 3=1
\1-grams:
-1 </s>
-99 <s>
-1 A
-2 TEA
-1 COLD
-1 THE
\2-grams:
-0.5 COLD TEA
-0.9 A COLD
-0.1 UNKNOWN TEA
\3-grams:
-0.01 THE COLD TEA
\end\
""".splitlines()


def test_clip_quantize_and_bind_to_vocabulary():
    blob = extract(MODEL, LABELS)
    table = Associations(blob, LABELS[::-1])
    assert table.gain(("a", "cold"), "tea") == pytest.approx(1.5 * math.log(10), abs=0.016)
    assert table.gain(("the", "cold"), "tea") > 4
    assert table.gain(("unknown",), "tea") == 0
    assert table.gain(None, "tea") == 0
    assert len(Associations(extract(MODEL, LABELS, 1, 0), LABELS).bonus) == 1
    with pytest.raises(ValueError):
        Associations(blob, ["other"])


def test_trigram_reorders_two_histories_ending_in_the_same_word():
    table = Associations(extract(MODEL, LABELS), LABELS)
    paths = (
        [[0, 0], [1, -1], [2, -1]],
        [[0, 3], [1, -1], [2, -1]],
        [[0, 0.5], [0, math.inf], [0, math.inf]],
    )
    result = rescore(paths, [50] * 3, [(w,) for w in LABELS], table, weight=1)
    assert result == ["the", "cold", "tea"]


def test_leave_unseen_pairs_alone():
    class Local:
        def unigram(self, token):
            return 3

        def cost(self, left, token):
            return 4

    model = Combined(Local(), Associations(extract(MODEL, LABELS), LABELS))
    assert model.gain(("tea",), "cold") == -1
    assert model.gain(("cold",), "tea") > 2


def test_original_arpa_backoff_is_additive_in_log_space():
    from experiments.asr.arpa import Reference

    lines = [
        line.replace("-1 COLD", "-1 COLD -0.2").replace("-0.9 A COLD", "-0.9 A COLD -0.3")
        for line in MODEL
    ]
    ref = Reference(lines, LABELS)
    assert ref.gain(("a", "cold"), "tea") == pytest.approx(1.2 * math.log(10))
    assert ref.gain(("a", "cold"), "the") == pytest.approx(-0.5 * math.log(10))
    assert ref.gain(("the", "cold"), "tea") == pytest.approx(1.99 * math.log(10))
