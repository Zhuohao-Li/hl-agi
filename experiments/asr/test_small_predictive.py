"""The compact LM rule sees only the original training table."""

import bz2
from io import BytesIO

import numpy as np
import pytest

from experiments.asr import small_en as lm
from experiments.asr.test_small_en import WORDS, table


@pytest.mark.parametrize("half_nat", [False, True])
def test_predictive_rebuild_from_bytes_only(tmp_path, half_nat):
    source = table(tmp_path)
    options = {"half_nat": True} if half_nat else {"predictive": True}
    path = lm.pack(source, tmp_path / "packed", 20000, **options)
    packed = path.read_bytes()
    assert packed[:4] == b"EN4D"
    repeated = lm.pack(source, tmp_path / "another", len(packed), **options)
    assert repeated.read_bytes() == packed
    with pytest.raises(ValueError, match="budget"):
        lm.pack(source, tmp_path / "tiny", 1, **options)
    source.rename(tmp_path / "not-available")
    books = tmp_path / "work/data/lang_books"
    books.mkdir(parents=True)
    (books / "words.txt").write_text(WORDS)
    raw = lm.unpack(path.parent, tmp_path / "work", None)
    _, states, offsets = lm._read(raw / "G.carpa")
    _, ids, prob, child = lm._children(states, offsets[[2, 4]])
    assert ids.tolist() == [2, 5, 2]
    np.testing.assert_allclose(prob, [-2, -1, -1 if half_nat else -1.25], rtol=0, atol=0.125)
    assert states[offsets[4] + 1].view("f4") == -0.25
    _, _, _, child = lm._children(states, child)
    _, ids, prob, _ = lm._children(states, child)
    assert ids.tolist() == [5]
    np.testing.assert_allclose(prob, [-1 if half_nat else -0.75], rtol=0, atol=0.125)


def test_priority_keeps_history_under_single_arc_budget(tmp_path):
    source = table(tmp_path) / "data/lang_fourgram/G.carpa"
    info, states, offsets = lm._read(source)
    states = states.copy()
    # There is just one path to a four-gram. Weaken the direct <s> cat
    # bigram so that it competes with the better-scoring leaf cat </s>.
    _, _, _, inner = lm._children(states, offsets[[4]])
    states[inner] = np.float32(-1.5).view("i4")
    # Three arcs total, hence only one continuation per order.
    payload = lm._encode_lm(info, states, offsets, 3, predictive=True)
    result = tmp_path / "restored"
    lm._write(BytesIO(payload), result, bz2.decompress, entropy=True)
    _, restored, idx = lm._read(result)
    _, first, _, child = lm._children(restored, idx[[2, 4]])
    assert first.tolist() == [2]
    _, second, _, child = lm._children(restored, child)
    assert second.tolist() == [2]
    _, final, costs, _ = lm._children(restored, child)
    assert final.tolist() == [5]
    assert costs.tolist() == [-0.75]
    # The old rule loses the only surviving prefix in this tiny table.
    with pytest.raises(ValueError, match="No four-gram"):
        lm._encode_lm(info, states, offsets, 3, coverage=True, entropy=True)
