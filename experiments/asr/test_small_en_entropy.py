"""Conditional word ranks and integer entropy lanes round-trip in isolation."""

from io import BytesIO

import numpy as np
import pytest

from experiments.asr import small_en_entropy as codec


@pytest.mark.parametrize("size", [1, 4095, 4096, 4097, 32771])
def test_lane_boundaries_and_singletons(size):
    rng = np.random.default_rng(17)
    contexts = rng.integers(0, 8, size=size, dtype="i4")
    values = rng.integers(0, 256, size=size, dtype="i4")
    values[contexts == 0] = 255
    packed = codec._encode(values, contexts)
    np.testing.assert_array_equal(codec._decode(packed, contexts), values)
    with pytest.raises(ValueError):
        codec._decode(packed + b"\x00\x00", contexts)


def test_conditional_ranks_ties_and_escape_above_65535():
    # A B is followed by a frequent and an unseen continuation. The latter
    # falls after 300 available suffix words and rank 65,399, so the gap
    # needs an extra bit. Four-gram histories exercise both hit and miss.
    ids = np.arange(1, 65401, dtype="u2")
    first = (ids, np.full(len(ids), -4.25, "f4"), None, None)
    counts = np.zeros(len(ids), "i4")
    counts[:2] = [1, 300]
    bigram = (
        np.r_[1, np.arange(300)].astype("u2"),
        np.r_[-1, np.full(300, -3)].astype("f4"),
        counts,
        np.zeros(len(counts), "f4"),
    )
    tri_count = np.zeros(301, "i4")
    tri_count[0] = 2
    tri_count[8] = 1
    trigram = (
        np.array([7, 65399, 4], "u2"),
        np.array([-1.25, -4, -2.5], "f4"),
        tri_count,
        np.zeros(len(tri_count), "f4"),
    )
    fourgram = (
        np.array([4, 5000], "u2"),
        np.array([-0.25, -2], "f4"),
        np.array([1, 1, 0], "i4"),
        np.array([-0.5, -0.75, 0], "f4"),
    )
    levels = [first, bigram, trigram, fourgram]
    blob = codec.encode_body(levels, ids)
    restored = codec.decode_body(BytesIO(blob), first, ids)
    for before, after in zip(levels[1:], restored[1:], strict=True):
        for expected, actual in zip(before, after, strict=True):
            np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="quantization"):
        codec.decode_body(BytesIO(b"\x00" + blob[1:]), first, ids)


def test_conditional_pack_matches_decoded_reference(tmp_path):
    from experiments.asr import small_en
    from experiments.asr.test_small_en import WORDS, table

    root = table(tmp_path)
    models = []
    for entropy in (False, True):
        path = tmp_path / str(entropy)
        archive = small_en.pack(root, path, 20000, coverage=True, entropy=entropy)
        assert archive.read_bytes()[:4] == (b"EN4D" if entropy else b"EN4B")
        with pytest.raises(ValueError, match="budget"):
            small_en.pack(root, path, 1, coverage=True, entropy=entropy)
        book = path / "data/lang_books"
        book.mkdir(parents=True)
        (book / "words.txt").write_text(WORDS)
        model = small_en.unpack(path, path, None) / "G.carpa"
        models.append(model.read_bytes())
    assert models[0] == models[1]
