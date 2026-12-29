from hashlib import sha256
from io import BytesIO

import pytest

from experiments.asr import english_text as corpus


def test_exclude_the_whole_speaker_and_preserve_repetitions(monkeypatch, tmp_path):
    groups = [
        [
            {"speaker_id": 460, "id": "460-1-0001", "text": "HELD OUT"},
            {"speaker_id": 123, "id": "123-1-0001", "text": "ONE"},
        ],
        [
            {"speaker_id": 460, "id": "460-2-0002", "text": "ALSO HELD OUT"},
            {"speaker_id": 4601, "id": "4601-3-0003", "text": "ONE"},
        ],
    ]
    expected = b"123-1-0001\tONE\n4601-3-0003\tONE\n"
    monkeypatch.setattr(corpus, "SHA256", sha256(expected).hexdigest())
    monkeypatch.setattr(corpus, "CACHE", tmp_path)
    monkeypatch.setattr(corpus, "SIZES", (123, 456))
    monkeypatch.setattr(corpus, "SOURCE_ROWS", 4)
    monkeypatch.setattr(corpus, "_shard", lambda i: groups[i])
    with pytest.raises(FileNotFoundError):
        corpus.sentences()
    corpus.prepare()
    assert corpus.sentences() == ["ONE", "ONE"]
    monkeypatch.setattr(corpus, "_shard", lambda _: pytest.fail("unexpected download"))
    corpus.prepare()
    (tmp_path / "train.100.tsv").write_bytes(expected.replace(b"123-", b"460-"))
    with pytest.raises(ValueError, match="utterance IDs"):
        corpus.sentences()


def test_mismatched_speaker_ids_and_duplicate_records_are_rejected():
    row = {"speaker_id": 123, "id": "123-1-0000", "text": "ONE"}
    for invalid in ([row, row], [dict(row, id="460-1-0000")], [dict(row, text="")]):
        with pytest.raises(ValueError, match="Invalid training record"):
            list(corpus._filtered(invalid))


def test_full_file_response_is_rejected_before_reading_audio(monkeypatch):
    class Response(BytesIO):
        status = 200

        def read(self, *args):
            pytest.fail("must not download the audio shard")

    monkeypatch.setattr(corpus, "urlopen", lambda *a, **kw: Response())
    with pytest.raises(ValueError, match="range response"):
        corpus._fetch("https://example.org/0000.parquet", 500000, 499992, 500000)
