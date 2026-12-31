"""Exercise bundle-only rank coding without any speech or training assets."""

import bz2
import struct
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from experiments.asr import small_bundle, small_en
from experiments.asr import small_en_entropy as codec


def _synthetic(implicit):
    # Equal unigram costs keep the rank stable, including sentence boundaries.
    # Word 1 sees a single continuation, word 2 has a 300-entry suffix list.
    # The missing trigram continuation is ranked 300 + 65,399, a 17-bit escape.
    ids = np.arange(1, 65401, dtype="u2")
    first = (ids, np.full(len(ids), -4.25, dtype="f4"), None, None)
    q = 4 if implicit else 2
    rng = np.random.default_rng(98)

    def level(n, ranks):
        ranks = np.asarray(ranks, dtype="u2")
        p = -rng.integers(0, 40, len(ranks)).astype("f4") / q
        b = np.zeros_like(n, dtype="f4")
        b[n > 0] = -rng.integers(-1, 8, int((n > 0).sum())).astype("f4") / 4
        return ranks, p, n, b

    counts = np.zeros(len(ids), "i4")
    counts[:2] = [1, 300]
    counts[2:258] = 256
    bigrams = level(counts, np.r_[1, np.arange(300), np.tile(np.arange(256), 256)])
    tri = np.zeros(len(bigrams[0]), "i4")
    tri[0] = 2
    tri[1024::4] = 3
    size = len(tri[1024::4])
    suffix = np.column_stack(
        [rng.integers(0, 10, size), rng.integers(10, 80, size), rng.integers(80, 65400, size)]
    )
    trigrams = level(tri, np.r_[7, 65399, suffix.ravel()])
    four = np.zeros(len(trigrams[0]), "i4")
    four[::3] = 2
    size = len(four[::3])
    fourgrams = level(
        four, np.column_stack([rng.integers(0, 40, size), rng.integers(40, 65400, size)]).ravel()
    )
    head = (b"EN4J" if implicit else b"EN4D") + bytes(32)
    head += small_en._INFO.pack(4, 1, 4, 2, 4, 3, 4, 4) + struct.pack("<I", len(ids) + 1)
    head += small_en._encode(*first[:2], blocksort=True)
    if not implicit:
        head += ids.astype("<u2").tobytes()
    body = codec.encode_body(
        [first, bigrams, trigrams, fourgrams], ids, q=q, compact=implicit, lanes=128
    )
    return head, body


@pytest.mark.parametrize("implicit", [True, False])
def test_unmodified_carpa_in_both_precision_settings(tmp_path, implicit):
    head, body = _synthetic(implicit)
    original = head + body
    assets = tmp_path / "assets"
    (assets / "en_lm").mkdir(parents=True)
    (assets / "en_lm/english.lm").write_bytes(original)
    app = tmp_path / "app.pyz"
    small_bundle._write(app, assets)
    with ZipFile(app) as z:
        stored = z.read("en_lm/english.lm")
    assert len(stored) < len(original)
    assert stored.startswith(head)
    assert stored[len(head)] == body[0] | codec._FOLDED
    assert codec.repack(stored) == stored
    before, after = tmp_path / "old", tmp_path / "new"
    for data, path in [(original, before), (stored, after)]:
        small_en._write(BytesIO(data[36:]), path, bz2.decompress, entropy=True, implicit=implicit)
    assert before.read_bytes() == after.read_bytes()
    with pytest.raises(ValueError, match="Trailing"):
        codec.repack(original + b"extra")
    with pytest.raises(ValueError, match="Truncated"):
        small_en._write(
            BytesIO(stored[36:-1]),
            tmp_path / "corrupt",
            bz2.decompress,
            entropy=True,
            implicit=implicit,
        )


def test_variable_width_ranks_do_not_wrap_or_hide_truncation():
    values = np.array([0, 1, 2, 3, 4, 5, 7, 8, 255, 256, 65535, 65536, 65537, 131071], "i4")
    contexts = values % 5
    stream = BytesIO()
    codec._field(stream, contexts, values, 256, bits=2)
    stream.seek(0)
    np.testing.assert_array_equal(codec._field(stream, contexts, None, 256, bits=2), values)
    assert not stream.read()
    with pytest.raises(ValueError, match="Truncated"):
        codec._field(BytesIO(stream.getvalue()[:-1]), contexts, None, 256, bits=2)
    for data in (b"EN4A" + bytes(70000), b"EN4B", b"EN4J"):
        assert codec.repack(data) is data
