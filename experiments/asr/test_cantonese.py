from io import BytesIO

import pytest

from experiments.asr import cantonese as yue


def test_two_sources_same_digits_no_speaker_overlap():
    rows = yue._manifest()
    assert len({path for path, *_ in rows}) == 20
    assert [(digit, speaker, split) for _, digit, speaker, split in rows] == [
        (str(d), name, role)
        for name, role in (("kt", "enroll"), ("wong", "test"))
        for d in range(10)
    ]
    for row in rows:
        path, url = yue._source(row)
        assert path.stem == yue.JYUTPING[int(row[1])]
        assert url.endswith(path.name)
    assert yue._source(rows[5])[1].endswith("kt/ng/5/ng5.opus")
    assert yue._source(rows[17])[1].endswith("jyutping-wong/cat1.wav")


def test_check_before_conversion_and_verify_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(yue, "CACHE", tmp_path)
    rows = yue._manifest()
    monkeypatch.setattr(yue, "urlopen", lambda url, timeout: BytesIO(url.encode()))
    monkeypatch.setattr(yue, "_convert", lambda *_: pytest.fail("converted unverified source"))
    with pytest.raises(FileNotFoundError, match="cantonese"):
        yue.records()
    with pytest.raises(ValueError, match="Source SHA-256 mismatch"):
        yue.prepare()

    monkeypatch.setattr(yue, "SOURCE_SHA256", yue._digest(map(yue._source, rows)))
    monkeypatch.setattr(yue, "_convert", lambda src, dest: dest.write_bytes(src.read_bytes()))
    monkeypatch.setattr(yue, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    yue.prepare()
    assert yue.records() == rows
    rows[0][0].write_bytes(b"modified")
    with pytest.raises(ValueError, match="Converted"):
        yue.records()
    yue.prepare()
    assert yue.records() == rows
    yue._source(rows[0])[0].write_bytes(b"modified")
    with pytest.raises(ValueError, match="source"):
        yue.records()
