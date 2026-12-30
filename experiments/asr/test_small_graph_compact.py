"""Synthetic HLG1 fixtures, no Kaldi or training inputs required."""

import struct
from io import BytesIO

import numpy as np
import pytest

from experiments.asr import small_en, small_graph, small_graph_en
from experiments.asr import small_graph_compact as codec


def _payload():
    # 0 = empty history, 1 = BOS, 2/3 = a/b, 4/5/6 = BOS-a, a-b, b-a.
    # x has no continuations. #0 is ID 4 and BOS/EOS are 5/6.
    states = [3, 3, 2, 2, 2, 2, 2]
    labels = [1, 2, 3, 1, 2, 4, 2, 4, 1, 4, 2, 4, 1, 4, 2, 4]
    fresh = [1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    cost = [1, 0.75, 3, 0.5, 0.75, 0.75, 0.25, 0.25, 0.5, 0.5, 0.25, 0.5, 0.25, 0.75, 0.5, 0.25]
    return b"".join(
        (
            small_graph_en._PREFIX,
            struct.pack("<Qqqq", 3, 1, 7, 0),
            np.asarray(states, "<u2").tobytes(),
            np.asarray([2, np.inf, 1, 2, np.inf, 0.75, np.inf], "<f4").tobytes(),
            np.packbits(fresh).tobytes(),
            np.asarray(labels, "<u2").tobytes(),
            np.asarray(cost, "<f4").tobytes(),
        )
    )


def _carpa(path):
    def level(rank, prob, count, backoff):
        return small_en._encode(
            np.asarray(rank, "u2"),
            np.asarray(prob, "f4"),
            np.asarray(count, "i4"),
            np.asarray(backoff, "f4"),
        )

    ids = np.array([1, 2, 3, 5, 6], "<u2")
    src = b"".join(
        (
            small_en._INFO.pack(4, 5, 4, 6, 4, 1, 4, 4),
            struct.pack("<I", 7),
            small_en._encode(ids, np.array([-1, -0.75, -3, -63, -2], "f4")),
            ids.tobytes(),
            level(
                [1, 4, 0, 4, 0, 1],
                [-0.25, -1, -0.5, -2, -0.5, -0.75],
                [2, 2, 0, 2, 0],
                [-0.25, -0.5, 0, -0.75, 0],
            ),
            level(
                [0, 4, 1, 1],
                [-0.25, -0.75, -0.5, -0.25],
                [2, 0, 1, 0, 1, 0],
                [-0.75, 0, -0.25, 0, -0.5, 0],
            ),
            level([2], [-0.25], [1, 0, 0, 0], [-0.75, 0, 0, 0]),
        )
    )
    small_en._write(BytesIO(src), path)


def test_quantized_grammar():
    packed = codec.quantize(_payload(), 4)
    assert codec.expand(packed) == _payload()
    with pytest.raises(ValueError):
        codec.expand(packed[:-1])
    with pytest.raises(ValueError):
        codec.quantize(_payload(), 16)


def test_shared_grammar(tmp_path):
    lm = tmp_path / "G.carpa"
    _carpa(lm)
    seed = codec.shared_seed(_payload())
    assert codec.from_lm(seed, lm, 4) == small_graph_en.decode(_payload())
    with pytest.raises(ValueError, match="word IDs"):
        codec.from_lm(seed[:-1], lm, 4)


@pytest.mark.parametrize("mode", [None, 4, "shared"])
def test_grammar_seed(tmp_path, mode):
    base = tmp_path / "data/lang_books"
    (base / "phones").mkdir(parents=True)
    fst = small_graph_en.decode(_payload())
    for name in small_graph._FILES:
        (base / name).write_bytes(fst if name == "G.fst" else b"copy")
    seed = tmp_path / "en_graph"
    small_graph.pack(tmp_path, seed, english_grammar=mode)
    restored = small_graph.unpack(seed, tmp_path / "out", None, compile_graph=False)
    if mode == "shared":
        assert (restored / "G.fst").read_bytes() == codec.shared_seed(_payload())
        with pytest.raises(ValueError, match="lexicon"):
            small_graph.unpack(seed, tmp_path / "bad", None)
    else:
        assert (restored / "G.fst").read_bytes() == fst


def test_bundle_rejects_unusable_grammar_settings_before_training(tmp_path):
    from experiments.asr import small_bundle

    app = tmp_path / "bad.pyz"
    with pytest.raises(ValueError, match="requires --lexicon"):
        small_bundle.build(app, 100, english_grammar="shared")
    for bad in (0, 16, True, 1.5, "sharedX"):
        with pytest.raises(ValueError, match="english-grammar"):
            small_bundle.build(app, 100, english_grammar=bad)
