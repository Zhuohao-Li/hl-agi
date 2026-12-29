import gzip
import hashlib
from io import BytesIO

import numpy as np
import pytest

from experiments.cifar import published


def test_weights_download_once_and_recheck_cache(monkeypatch, tmp_path):
    data = b"test rules"
    requests = []

    def fetch(url, timeout):
        requests.append(url)
        return BytesIO(data)

    monkeypatch.setattr(published, "CACHE", tmp_path)
    monkeypatch.setattr(published, "urlopen", fetch)
    monkeypatch.setattr(published, "WEIGHTS_SHA256", hashlib.sha256(data).hexdigest())
    path = published.weights()
    assert path == tmp_path / "rules" / "published.bin"
    assert published.weights().read_bytes() == data
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        published.weights()
    assert requests == [f"{published.BASE}/weights/rules"]


def test_bad_download_is_never_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(published, "CACHE", tmp_path)
    monkeypatch.setattr(published, "urlopen", lambda *a, **kw: BytesIO(b"invalid"))
    with pytest.raises(ValueError, match="SHA-256"):
        published.predictions()
    assert not (tmp_path / "rules" / "predictions.csv.gz").exists()


def test_predictions_select_test_rules_in_source_order(monkeypatch, tmp_path):
    path = tmp_path / "fake.csv.gz"
    monkeypatch.setattr(published, "_verified", lambda *args: path)
    with gzip.open(path, "wt") as f:
        f.write("split,source_row,label,rules\nval,9,5,3\n")
        for index in range(10_000):
            f.write(f"test,{index},0,{index % 100}\n")
    pred = published.predictions()
    assert pred.dtype == np.uint8
    np.testing.assert_array_equal(pred, np.arange(10_000) % 100)


@pytest.mark.parametrize("rows", ["test,0,2\n", "test,1,3\n", "test,0,100\n"])
def test_reject_incomplete_or_misaligned_predictions(monkeypatch, tmp_path, rows):
    path = tmp_path / "fake.csv.gz"
    monkeypatch.setattr(published, "_verified", lambda *args: path)
    with gzip.open(path, "wt") as f:
        f.write("split,source_row,rules\n" + rows)
    with pytest.raises(ValueError):
        published.predictions()
