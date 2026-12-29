"""Use tiny fake HTTP responses, including interruptions and ignored Range headers."""

from hashlib import md5
from io import BytesIO

import pytest

from experiments.asr import kaldi_full_download as download


class Response(BytesIO):
    def __init__(self, data, span, status=206):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": f"bytes {span}/{download.SIZE}"}


@pytest.fixture
def source(monkeypatch):
    data = b"abcdefghijklmno"
    monkeypatch.setattr(download, "SIZE", len(data))
    monkeypatch.setattr(download, "CHUNK", 4)
    monkeypatch.setitem(download.CHECKSUMS, download.ARCHIVE, md5(data).hexdigest())
    monkeypatch.setattr(download, "sleep", lambda _: None)
    return data


def test_resume_only_missing_ranges(tmp_path, monkeypatch, source):
    ranges = tmp_path / "ranges"
    ranges.mkdir()
    (ranges / "0.part").write_bytes(source[:3])
    (ranges / "8.part").write_bytes(source[8:11])
    calls = []

    def fetch(request, timeout):
        span = request.headers["Range"].split("=")[1]
        calls.append((request.host, span))
        start, last = map(int, span.split("-"))
        stop = start + 2 if len(calls) == 1 else last + 1
        return Response(source[start:stop], span)

    monkeypatch.setattr(download, "urlopen", fetch)
    assert download.prepare(tmp_path, jobs=1).read_bytes() == source
    assert download.prepare(tmp_path, jobs=1).read_bytes() == source
    assert [part for _, part in calls] == ["3-6", "5-6", "7-7", "11-14"]
    assert calls[0][0] != calls[1][0]


def test_reject_unverified_archive_and_bad_ranges(tmp_path, monkeypatch, source):
    monkeypatch.setattr(download, "urlopen", lambda *_a, **_kw: Response(source, "0-14", 200))
    with pytest.raises(OSError, match="Unexpected range"):
        download._fetch(tmp_path, 3, 5, 0)
    assert not (tmp_path / "3.part").exists()
    with pytest.raises(ValueError, match="Overlapping"):
        download._gaps([(0, 6), (3, 7)])
    (tmp_path / download.ARCHIVE).write_bytes(source[::-1])
    with pytest.raises(ValueError, match="checksum"):
        download.prepare(tmp_path, jobs=1)
