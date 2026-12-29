"""Test additional training data preparation with synthetic recordings only."""

import csv
import hashlib
import io
import wave

import pytest

from experiments.asr import libri_more as more


def test_excludes_old_and_repeated_audio_or_ids():
    groups = [
        [("3-1-0", "OLD", 8, "new"), ("4-1-0", "DUPLICATE", 8, "old")],
        [("5-1-0", "FRESH", 8, "new"), ("6-1-0", "AGAIN", 8, "new")],
        [("5-1-0", "REPEATED", 8, "other"), ("7-1-0", "OK", 8, "ok")],
    ]
    data = more._manifest(groups, {"3-1-0"}, {"old"})
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    assert [(r["id"], r["text"]) for r in rows] == [("5-1-0", "FRESH"), ("7-1-0", "OK")]


@pytest.mark.parametrize(
    ("key", "speaker"), [("460-1-2", 460), ("460-1-2", 4), ("../x", 4), ("3-1-2", 4)]
)
def test_rejects_held_out_or_malformed_ids_before_decoding(key, speaker):
    with pytest.raises(ValueError):
        more._convert({"id": key, "speaker_id": speaker, "text": "EXAMPLE"})


def test_refuses_unselected_shards_before_network():
    assert 6 not in more.GROUPS
    with pytest.raises(ValueError, match="range"):
        more._range(6, 0, 100)


def test_records_verifies_manifest_and_pcm_without_external_libraries(tmp_path, monkeypatch):
    monkeypatch.setattr(more, "CACHE", tmp_path)
    key, text, pcm = "1-2-3", "ONE TWO", b"\x01\x00" * 100
    with pytest.raises(FileNotFoundError, match="libri_more"):
        more.records()
    monkeypatch.setattr(more, "_group", lambda group: [None])
    monkeypatch.setattr(more, "_convert", lambda row: (key, text, pcm))
    data = more._manifest([more._extract((0, 1))], set(), set())
    monkeypatch.setattr(more, "MANIFEST_SHA256", hashlib.sha256(data).hexdigest())
    path, manifest = tmp_path / f"{key}.wav", tmp_path / "manifest.csv"
    manifest.write_bytes(data)
    assert more.records() == [(path, text, "1", key)]
    more.prepare()  # A verified cache needs no old files or network.
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(b"\x02\x00" * 100)
    with pytest.raises(ValueError, match="Changed training audio"):
        more.records()
    manifest.write_bytes(data + b"\n")
    with pytest.raises(ValueError, match="transcripts"):
        more.records()


def test_training_ranges_are_exact_and_bounded(monkeypatch):
    archive = b"0123456789"
    calls = []

    def fetch(request, timeout):
        start, stop = map(int, request.get_header("Range")[6:].split("-"))
        calls.append((start, stop))
        reply = io.BytesIO(archive[start : stop + 1])
        reply.status = 206
        reply.headers = {"Content-Range": f"bytes {start}-{stop}/{more.source.SIZES[0]}"}
        return reply

    monkeypatch.setattr(more, "CHUNK", 3)
    monkeypatch.setattr(more, "urlopen", fetch)
    assert more._range(0, 2, 10) == b"23456789"
    assert calls == [(2, 4), (5, 7), (8, 9)]
    with pytest.raises(ValueError, match="Incomplete audio"):
        more._range(0, 9, 12)
