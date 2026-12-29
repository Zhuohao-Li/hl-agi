import numpy as np
import pytest

from experiments.asr.book import LIMIT, Book, encode, pack, unpack


def sample(seed):
    return np.random.default_rng(seed).integers(-100, 100, (17, 13), dtype=np.int8)


def test_quantized_template_odd_nibble_and_clipping():
    for n in [16, 17]:
        x = sample(0)[:n]
        assert len(pack(x)) == (13 * n + 1) // 2
        np.testing.assert_array_equal(unpack(pack(x), n), np.rint(x / 8).clip(-8, 7) * 8)


def test_online_relabel_and_persistence(tmp_path):
    path = tmp_path / "voice.bin"
    book = Book.load(path)
    assert book.rank(sample(1)) == []
    book.teach("开灯", sample(1), "粤语")
    book.teach("lights off", sample(2), "en")
    book.teach("关灯", sample(1), "粤语")
    assert len(book.items) == 2
    book.save(path)
    saved = Book.load(path)
    assert saved.dump() == book.dump()
    assert saved.rank(sample(1))[0] == ("关灯", 0)
    assert saved.rank(sample(1), "en")[0][0] == "lights off"
    assert saved.rank(sample(1), "missing") == []
    path.write_bytes(saved.dump()[:-1])
    with pytest.raises(ValueError):
        Book.load(path)


def test_new_accent_cannot_evict_prior_dialect():
    book = Book()
    book.teach("one", sample(0), "original")
    for i in range(1, LIMIT * 2):
        book.teach("one", sample(i), "local")
    assert len(book.items) == LIMIT + 1
    assert book.rank(sample(0), "original") == [("one", 0)]
    with pytest.raises(ValueError):
        book.teach(" ", sample(5))
    with pytest.raises(ValueError):
        encode(np.ones(48001))
