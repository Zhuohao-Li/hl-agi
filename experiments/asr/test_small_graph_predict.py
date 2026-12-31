"""A tiny grammar with unequal 3-gram and 4-gram supports."""

import struct
from io import BytesIO

import numpy as np
import pytest

from experiments.asr import small_bundle, small_en
from experiments.asr import small_en_entropy as ans
from experiments.asr import small_graph_compact as compact
from experiments.asr import small_graph_en as fst
from experiments.asr import small_graph_predict as codec


def _model(fold):
    first = (np.arange(1, 7, dtype="u2"), np.array([-2, -2, -4, -1, -10, -3], "f4"), None, None)
    ranked = np.array([5, 4, 2, 6, 1, 3], "u2")

    def level(words, counts):
        values = -np.arange(1, len(words) + 1, dtype="f4") / 2
        return (np.array(words, "u2"), values, np.array(counts, "i4"), np.zeros(len(counts), "f4"))

    levels = [
        first,
        level([2, 5, 1, 1, 4], [1, 1, 1, 0, 2, 0]),
        level([1, 5, 5], [2, 0, 0, 0, 1]),
        level([5], [1, 0, 0]),
    ]
    header = (
        b"EN4D" + bytes(32) + small_en._INFO.pack(4, 5, 4, 6, 4, 1, 4, 4) + struct.pack("<I", 7)
    )
    header += small_en._encode(*first[:2], blocksort=True) + ranked.astype("<u2").tobytes()
    if not fold:
        return header + ans.encode_body(levels, ranked, q=2)
    body = BytesIO()
    body.write(bytes([2 | ans._FOLDED]))
    ctx = ans._Context(first, ranked, 2)
    for k, table in enumerate(levels[1:], 2):
        ans._fold(ctx, body, k, 1024, table)
    return header + body.getvalue()


def _grammar(start):
    # New states are numbered in word-ID order. A trigram history and several
    # continuations do not occur in the LM, and one state only backs off.
    rows = [[1, 2, 3, 4], [1, 2, 4, 7], [1, 2, 7], [3, 7], [7], [3, 7], [2, 3, 4, 7], [1, 7]]
    count = np.array([len(row) for row in rows], "<u2")
    labels = np.concatenate(rows).astype("<u2")
    fresh = np.zeros(len(labels), bool)
    fresh[[0, 1, 3, 4, 5, 9]] = True
    cost = np.arange(len(labels), dtype="<f4") % 7
    cost[:4] = [3, 2, 4, 1]
    final = np.full(len(rows), np.inf, "<f4")
    final[[1, 3, 5]] = 2.25
    payload = b"".join(
        (
            fst._PREFIX,
            struct.pack("<Qqqq", 3, start, len(rows), 0),
            count.tobytes(),
            final.tobytes(),
            np.packbits(fresh).tobytes(),
            labels.tobytes(),
            cost.tobytes(),
        )
    )
    return compact.quantize(payload, 12)


@pytest.mark.parametrize("start", [1, 2])
def test_cross_grammar_exact_reconstruction_in_both_lm_encodings(tmp_path, start):
    grammar = _grammar(start)
    old = codec._convert(grammar, _model(False), False)
    new = codec._convert(grammar, _model(True), False)
    assert old == new
    path = tmp_path / "en_lm/english.lm"
    path.parent.mkdir()
    path.write_bytes(_model(True))
    assert "small_graph_predict" in small_bundle._runtime_modules(tmp_path)
    restored = codec.transform(old, path, True)
    assert restored == grammar
    assert fst.decode(compact.expand(restored)) == fst.decode(compact.expand(grammar))
    with pytest.raises(ValueError, match="checksum"):
        codec.transform(old[:-32] + bytes(32), path, True)
    with pytest.raises(ValueError, match="Trailing"):
        codec.transform(old[:-32] + b"x" + old[-32:], path, True)
    path.write_bytes(b"EN4J")
    assert "small_graph_predict" not in small_bundle._runtime_modules(tmp_path)
    assert codec.transform(grammar, path, False) == grammar
    assert codec.transform(grammar, tmp_path / "missing", False) == grammar
