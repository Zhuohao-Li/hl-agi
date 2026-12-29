"""Verify supplemental AISHELL-1 selection with synthetic local PCM only."""

import io
import wave
from hashlib import sha256

import pytest

from experiments.asr import aishell_more as more


def _wav(level):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", ""))
        wav.writeframes(bytes([level, 0]) * 1600)
    return stream.getvalue()


def _label(key):
    return {"audio": {"path": f"{key}.wav"}, "text": "你好", "duration": 0.1}


def test_matches_from_tail_and_checks_source_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(more.source, "ROOT", tmp_path)
    monkeypatch.setattr(more.source, "CACHE", tmp_path / "old")
    monkeypatch.setattr(more, "CACHE", tmp_path / "extra")
    labels = [_label(f"BAC009S{n:04d}W0031") for n in (1, 2, 723, 4)]
    clips = [_wav(n) for n in (2, 3, 4)]
    old = {
        (8, 103): {
            "id": "BAC009S0004W0031",
            "sha256": sha256(clips[-1]).hexdigest(),
            "text": "你好",
        }
    }
    rows = list(more._match(tmp_path, 8, 100, clips, labels, old))
    assert len(rows) == 1
    row = rows[0]
    assert row["row"] == 101 and row["speaker"] == "S0002"
    assert row["path"] == "extra/BAC009S0002W0031.wav"
    assert row["pcm_sha256"] == sha256(bytes([2, 0]) * 1600).hexdigest()
    assert [p.stem for p in tmp_path.glob("*.wav")] == [row["id"]]
    with pytest.raises(ValueError, match="tail"):
        list(more._match(tmp_path, 8, 100, [_wav(7)], labels, old))
    with pytest.raises(ValueError, match="overlap"):
        list(more._match(tmp_path, 8, 100, [], labels, old))


def test_rejects_original_and_repeated_audio_ids_and_held_speaker(tmp_path):
    path = tmp_path / "original.wav"
    path.write_bytes(_wav(1))
    old = [(path, "text", "S0002", "a")]

    def row(key, level, speaker="S0003"):
        return {
            "id": key,
            "speaker": speaker,
            "pcm_sha256": sha256(bytes([level, 0]) * 1600).hexdigest(),
        }

    batches = [
        [row("a", 2), row("b", 1), row("c", 3, more.HELD), row("d", 4)],
        [row("d", 5), row("f", 4), row("g", 7)],
    ]
    assert list(more._select(old, batches)) == [row("d", 4), row("g", 7)]


def test_resume_publish_and_load_without_pyarrow_or_network(tmp_path, monkeypatch):
    old = tmp_path / "original"
    old.mkdir()
    path = old / "held.wav"
    path.write_bytes(_wav(1))
    (old / "manifest.jsonl").write_bytes(b"")
    cache = tmp_path / "extra"
    monkeypatch.setattr(more, "CACHE", cache)
    monkeypatch.setattr(more.source, "CACHE", old)
    monkeypatch.setattr(more.source, "SIZES", (1, 2))
    monkeypatch.setattr(more.source, "records", lambda: [(path, "test", more.HELD, "held")])
    count = []

    def fetch(work, shard, original):
        count.append(shard)
        key = f"BAC009S{shard:04d}W0001"
        clip = _wav(2 + shard)
        wav = work / f"{key}.wav"
        wav.write_bytes(clip)
        return [
            {
                "revision": more.source.REVISION,
                "split": "train",
                "shard": shard,
                "id": key,
                "speaker": f"S{shard:04d}",
                "text": "你好",
                "sha256": sha256(clip).hexdigest(),
                "pcm_sha256": more._pcm_digest(wav),
            }
        ]

    monkeypatch.setattr(more, "_fetch", fetch)
    # Simulate a prior run that only finished the second shard.
    more._collect([1])
    source, batches = more._collect()
    wanted = more._manifest(more._select(source, batches))
    monkeypatch.setattr(more, "MANIFEST_SHA256", sha256(wanted).hexdigest())
    more.prepare()
    assert count == [1, 0]
    assert not (cache / ".pending").exists()
    monkeypatch.setattr(more, "_collect", lambda: pytest.fail("unexpected download"))
    more.prepare()
    rows = more.records()
    assert [r[3] for r in rows] == ["BAC009S0000W0001", "BAC009S0001W0001"]
    assert all(r[0].parent == cache for r in rows)
    rows[0][0].write_bytes(_wav(9))
    with pytest.raises(ValueError, match="audio"):
        more.records()
    (cache / "manifest.jsonl").write_bytes(wanted + b" ")
    with pytest.raises(ValueError, match="manifest"):
        more.records()


def test_fetch_stops_at_the_first_byte_verified_overlap(tmp_path, monkeypatch):
    monkeypatch.setattr(more.source, "CACHE", tmp_path)
    clips = [_wav(i) for i in range(3)]
    previous = [{"id": "b"}, {"id": "c"}]
    for row, clip in zip(previous, clips[1:], strict=True):
        (tmp_path / f"{row['id']}.wav").write_bytes(clip)

    def entry(clip):
        return len(clip).to_bytes(4, "little") + clip

    data = b"partial WAV" + entry(clips[0]) + entry(clips[1]) + b"page" + entry(clips[2])
    calls = []

    def read(url, start, end):
        calls.append((start, end))
        return data[start:end]

    monkeypatch.setattr(more.source, "_range", read)
    assert more._clips("url", 0, len(data), previous) == clips
    assert calls == [(0, len(data) - len(entry(clips[2])))]
    (tmp_path / "b.wav").write_bytes(_wav(9))
    with pytest.raises(ValueError, match="first original"):
        more._clips("url", 0, len(data), previous)


def test_bound_range_requests_at_one_mib(monkeypatch):
    spans = []

    def block(url, start, end):
        spans.append((start, end))
        return bytes(end - start)

    monkeypatch.setattr(more.source, "_range", block)
    size = 1 << 20
    assert len(more._blocks("url", 10, 10 + size + 123)) == size + 123
    assert spans == [(10, 10 + size), (10 + size, 10 + size + 123)]
