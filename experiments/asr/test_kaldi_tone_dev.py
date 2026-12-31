"""Verify AISHELL development preparation with synthetic metadata and audio only."""

import io
import sys
import wave
from collections import Counter
from hashlib import sha256
from types import ModuleType

import pytest

from experiments.asr import kaldi_tone_dev as tone

KEY = "BAC009S0724W0123"


def _rows():
    return [
        (f"BAC009S{spk:04d}W{i:04d}", i // 2 + 1, shard, i)
        for shard, spk in enumerate((724, 725))
        for i in range(70)
    ]


def test_fixed_duration_tertiles_exclude_before_drawing():
    rows = _rows()
    excluded = {i: rows[i][0] for i in (0, 70)}
    chosen = tone._select(rows, excluded)
    assert len(chosen) == 120 and chosen == sorted(chosen)
    assert Counter((r[2], r[6]) for r in chosen) == {
        (speaker, group): 20 for speaker in ("S0724", "S0725") for group in (1, 2, 3)
    }
    for start in (0, 70):
        for j in range(3):
            block = range(start + 1 + 23 * j, start + 24 + 23 * j)
            expected = sorted(
                block, key=lambda i: sha256(f"tone-v1/{rows[i][0]}".encode()).digest()
            )[:20]
            assert {r[0] for r in chosen if r[0] in block} == set(expected)


def test_selection_rejects_duplicate_or_shifted_identifiers():
    rows = _rows()
    with pytest.raises(ValueError, match="Invalid"):
        tone._select(rows + rows[:1], {})
    with pytest.raises(ValueError, match="changed"):
        tone._select(rows, {1: rows[0][0]})
    with pytest.raises(ValueError, match="Too few"):
        tone._select(rows[:59], {})


def test_shard_size_and_sha_are_both_required(tmp_path, monkeypatch):
    path = tmp_path / "dev-0.parquet"
    path.write_bytes(b"ok")
    monkeypatch.setattr(tone, "SHARDS", (sha256(b"ok").hexdigest(),))
    monkeypatch.setattr(tone.kaldi_confirm, "SIZES", {"zh": (2,)})
    assert tone._sources(tmp_path) == [path]
    for data in [b"no", b"ok!"]:
        path.write_bytes(data)
        with pytest.raises(ValueError, match="shard"):
            tone._sources(tmp_path)


@pytest.fixture
def toy(tmp_path, monkeypatch):
    audio = io.BytesIO()
    pcm = b"\x00\x00\x01\x00"
    with wave.open(audio, "wb") as f:
        f.setparams((1, 2, 16000, 2, "NONE", "not compressed"))
        f.writeframes(pcm)
    contents = {
        "ids.txt": f"{KEY}\n",
        "selection.tsv": "frozen synthetic selection\n",
        "manifest.tsv": "id\tspeaker\tshard\trow\tframes\tstratum\tpcm_sha256\n"
        f"{KEY}\tS0724\t0\t0\t2\t1\t{sha256(pcm).hexdigest()}\n",
    }
    monkeypatch.setattr(
        tone, "FILES", {name: sha256(s.encode()).hexdigest() for name, s in contents.items()}
    )

    def freeze(folder, sources):
        for name in ("ids.txt", "selection.tsv"):
            (folder / name).write_text(contents[name])
        return [(0, KEY, "S0724", 0, 0, 2, 1)]

    monkeypatch.setattr(tone, "_freeze", freeze)
    monkeypatch.setattr(tone, "_sources", lambda root: [root / "synthetic"])
    reads = []

    class Table:
        def __init__(self, row):
            self.row = row

        def take(self, indices):
            assert indices == [0]
            return self

        def to_pylist(self):
            return [self.row]

    class Parquet:
        def __init__(self, path):
            assert path.name == "synthetic"

        def iter_batches(self, *, batch_size, columns, use_threads):
            reads.append(columns)
            assert not use_threads and "text" not in columns
            yield Table(
                {"audio": {"path": KEY + ".wav", "bytes": audio.getvalue()}, "duration": 2 / 16000}
            )

        def read(self, *, columns, use_threads):
            reads.append(columns)
            assert not use_threads
            return Table({"audio": {"path": KEY + ".wav"}, "text": "测试 A"})

    arrow = ModuleType("pyarrow")
    arrow.parquet = ModuleType("pyarrow.parquet")
    arrow.parquet.ParquetFile = Parquet
    monkeypatch.setitem(sys.modules, "pyarrow", arrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", arrow.parquet)
    paths = tone.prepare(tmp_path)
    assert paths == {KEY: tmp_path / "tone/audio" / (KEY + ".wav")}
    assert tone.prepare(tmp_path) == paths
    return reads


def test_no_text_access_before_complete_predictions(tmp_path, toy):
    for invalid in (None, {}, [KEY], {KEY: None}, {"foreign": []}, {KEY: [], "foreign": "ok"}):
        with pytest.raises(ValueError):
            tone.references(tmp_path, invalid)
    assert toy == [["audio.path", "audio.bytes", "duration"]]
    assert tone.references(tmp_path, {KEY: []}) == {KEY: list("测试a")}
    assert toy[-1] == ["audio.path", "text"]


@pytest.mark.parametrize("name", ["ids.txt", "manifest.tsv", "selection.tsv", f"audio/{KEY}.wav"])
def test_changed_manifest_or_audio_fails_before_references(tmp_path, toy, name):
    p = tmp_path / "tone" / name
    data = bytearray(p.read_bytes())
    data[-1] ^= 1
    p.write_bytes(data)
    with pytest.raises(ValueError, match="Changed"):
        tone.references(tmp_path, {KEY: "ok"})
    assert len(toy) == 1


@pytest.mark.parametrize("kind", ["same_id", "same_pcm", "same_speaker"])
def test_prior_recording_overlap_is_detected(tmp_path, toy, monkeypatch, kind):
    pcm = tone._manifest(tmp_path / "tone")[0]["pcm_sha256"]
    train = {
        "same_id": {KEY: "other"},
        "same_pcm": {"BAC009S0002W0123": pcm},
        "same_speaker": {"BAC009S0724W0124": "other"},
    }
    monkeypatch.setattr(
        tone, "_inventory", lambda files, digest: {} if digest == tone.PREVIOUS else train[kind]
    )
    with pytest.raises(ValueError, match="overlaps|reader"):
        tone.audit(tmp_path)


def test_rebuild_metadata_without_asking_for_text(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(tone.kaldi_confirm, "CACHE", tmp_path)

    class Metadata:
        def __init__(self, source):
            assert source == "synthetic"

        def read(self, *, columns, use_threads):
            assert columns == ["audio.path", "duration"] and not use_threads
            return self

        def to_pylist(self):
            return [{"audio": {"path": KEY + ".wav"}, "duration": 0.5}]

    arrow = ModuleType("pyarrow")
    arrow.parquet = ModuleType("pyarrow.parquet")
    arrow.parquet.ParquetFile = Metadata
    monkeypatch.setitem(sys.modules, "pyarrow", arrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", arrow.parquet)
    assert json.loads(tone._index(0, "synthetic")) == [[KEY, 8000]]
