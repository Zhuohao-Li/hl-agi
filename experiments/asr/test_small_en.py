"""The packed four-gram is rebuilt from its bytes and the shared word IDs."""

import bz2
import struct
import subprocess
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from experiments.asr import small_en as lm

WORDS = "<eps> 0\n<unk> 1\ncat 2\n#0 3\n<s> 4\n</s> 5\n"


def table(tmp_path):
    """A sparse vocabulary with <s> cat cat </s> as the only four-gram."""
    folder = tmp_path / "original/data/lang_fourgram"
    folder.mkdir(parents=True)
    (folder / "words.txt").write_text(WORDS)
    # The child lists below contain both inline scores and relative pointers.
    # All costs are multiples of one quantization step.
    states = b"".join(
        [
            struct.pack("<ffi", -3, 0, 0),  # 0 = unk
            struct.pack("<ffiifif", -2, -0.5, 2, 2, -2, 5, -1),  # 3 = cat
            struct.pack("<ffiii", -50, -0.25, 1, 2, 2 * (18 - 10) + 1),  # 10 = <s>
            struct.pack("<ffi", -2, 0, 0),  # 15 = </s>
            struct.pack("<ffiii", -1.25, -0.5, 1, 2, 2 * (23 - 18) + 1),  # 18 = <s> cat
            struct.pack("<ffiif", -0.5, -0.25, 1, 5, -0.75),  # 23 = <s> cat cat
        ]
    )
    with (folder / "G.carpa").open("wb") as f:
        f.write(lm._HEAD + lm._INFO.pack(4, 4, 4, 5, 4, 1, 4, 4))
        f.write(lm._STATES + struct.pack("<q", len(states) // 4) + states)
        f.write(lm._UNIGRAM + struct.pack("<i6q", 6, 0, 1, 4, 0, 11, 16) + lm._END)
    return tmp_path / "original"


def test_delta_resets_empty_contexts_and_extended_counts():
    counts = np.array([0, 255, 1, 301, 0], "i4")
    words = np.r_[np.arange(255), 0, np.arange(301) + 65000].astype("u2")
    probs = np.linspace(-12, 0, len(words), dtype="f4")
    backoff = np.array([0, -0.75, 1, 0.5, 0], "f4")
    packed = lm._encode(words, probs, counts, backoff)
    ids, scores, sizes, bows = lm._decode(BytesIO(packed), len(counts))
    np.testing.assert_array_equal(ids, words)
    np.testing.assert_array_equal(sizes, counts)
    np.testing.assert_array_equal(bows, backoff)
    np.testing.assert_allclose(scores, probs, rtol=0, atol=0.125)


@pytest.mark.parametrize("coverage", [False, True])
def test_restore_with_only_packed_lm_and_graph_word_table(tmp_path, coverage):
    source = table(tmp_path)
    packed, work = tmp_path / "packed", tmp_path / "work"
    size = lm.pack(source, packed, 1000, coverage=coverage).stat().st_size
    assert size < 1000
    assert (packed / "english.lm").read_bytes()[:4] == (b"EN4B" if coverage else b"EN4A")
    assert lm.pack(source, packed, size, coverage=coverage).stat().st_size == size
    source.rename(tmp_path / "not-available")
    books = work / "data/lang_books"
    books.mkdir(parents=True)
    (books / "words.txt").write_text(WORDS)
    result = lm.unpack(packed, work, None)
    assert (result / "words.txt").read_text() == WORDS
    _, states, addr = lm._read(result / "G.carpa")
    assert addr[3] == -1
    _, ids, probs, nxt = lm._children(states, addr[[2, 4]])
    assert ids.tolist() == [2, 5, 2]
    assert probs.tolist() == [-2, -1, -1.25]
    _, _, _, child = lm._children(states, nxt)
    _, ids, probs, _ = lm._children(states, child)
    assert ids.tolist() == [5]
    assert probs.tolist() == [-0.75]


@pytest.mark.parametrize("coverage", [False, True])
def test_reject_incompatible_graph_or_tiny_budget(tmp_path, coverage):
    source = table(tmp_path)
    packed = tmp_path / "packed"
    with pytest.raises(ValueError, match="budget"):
        lm.pack(source, packed, 1, coverage=coverage)
    path = lm.pack(source, packed, coverage=coverage)
    books = tmp_path / "data/lang_books"
    books.mkdir(parents=True)
    (books / "words.txt").write_text(WORDS.replace("cat", "dog"))
    with pytest.raises(ValueError, match="word IDs"):
        lm.unpack(packed, tmp_path, None)
    (books / "words.txt").write_text(WORDS)
    path.write_bytes(b"EN4?" + path.read_bytes()[4:])
    with pytest.raises(ValueError, match="version"):
        lm.unpack(packed, tmp_path, None)


@pytest.mark.parametrize("coverage", [False, True])
def test_native_lattice_final_cost_uses_fourgram(tmp_path, coverage):
    decoder = (
        Path(__file__).resolve().parents[2] / ".cache/kaldi/env/bin/lattice-lmrescore-const-arpa"
    )
    if not decoder.is_file():
        pytest.skip("Local Kaldi not installed")
    lm.pack(table(tmp_path), tmp_path / "packed", coverage=coverage)
    books = tmp_path / "data/lang_books"
    books.mkdir(parents=True)
    (books / "words.txt").write_text(WORDS)
    result = lm.unpack(tmp_path / "packed", tmp_path, None)
    out = subprocess.run(
        [decoder, "ark:-", result / "G.carpa", "ark,t:-"],
        input="utt \n0 1 2 0,0,1\n1 2 2 0,0,2\n2 0,0,\n\n",
        text=True,
        check=True,
        stdout=subprocess.PIPE,
    )
    assert float(out.stdout.strip().split()[-1].split(",")[0]) == pytest.approx(0.75)


def test_lookup_uses_shorter_order_backoff_for_missing_phrases():
    # Two explicit entries, sorted by key but not by storage order.
    keys = np.array([1 * 65536 + 7, 2 * 65536 + 8], "i8")
    order = np.array([1, 0])
    scores = np.array([-4.0, -3.0], "f4")
    bow = np.array([0.0, -0.5, -1.0], "f4")
    fallback = np.full(6, -8.0, "f4")
    positions = lm._lookup(
        (keys, order, scores, bow),
        np.array([2, -1, 1]),
        np.array([0, 0, 1, 1, 2, 2]),
        np.array([7, 8, 7, 8, 7, 8]),
        fallback,
    )
    assert positions.tolist() == [-1, 0, -1, -1, 1, -1]
    assert fallback.tolist() == [-9.0, -4.0, -8.0, -8.0, -3.0, -8.5]


def test_coverage_prior_uses_followers_and_backoff_only_on_active_histories():
    # Equal estimated visits for 2 followers with backoff 1/4, or 4 with 1/2.
    states = np.array([0, 0, 2, 0, 0, 4, 0, 0, 0], "i4")
    address = np.array([0, 3, 6, -1], "i4")
    bow = np.log(np.array([0.25, 0.5, 1, 1], "f4"))
    freq = np.array([-5, -5, -5, -5], "f4")
    change = lm._visit_adjustment(states, address, bow, freq, weight=0.5)
    np.testing.assert_allclose(change[:2], (np.log(8) + 5) / 2)
    np.testing.assert_array_equal(change[2:], [0, 0])


@pytest.mark.parametrize("coverage", [False, True])
def test_exact_and_pruned(tmp_path, coverage):
    model = lm._read(table(tmp_path) / "data/lang_fourgram/G.carpa")
    for limit, pruned in [(1000, False), (6, True)]:
        data = lm._encode_lm(*model, limit, coverage=coverage)
        path = tmp_path / f"test-{limit}.carpa"
        lm._write(BytesIO(data), path, bz2.decompress if coverage else zlib.decompress)
        _, states, address = lm._read(path)
        _, ids, prob, nxt = lm._children(states, address[[2, 4]])
        if not pruned:
            assert ids.tolist() == [2, 5, 2]
            assert prob.tolist() == [-2.0, -1.0, -1.25]
        else:
            assert len(ids) == 2
        _, _, _, nextrow = lm._children(states, nxt)
        _, ids, p4, _ = lm._children(states, nextrow)
        assert ids.tolist() == [5]
        assert p4.tolist() == [-0.75]
