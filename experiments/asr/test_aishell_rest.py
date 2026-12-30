"""Offline checks for the incremental AISHELL-1 training prefix."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import pytest

from experiments.asr import aishell_rest as rest
from experiments.asr.test_aishell_more import _label, _wav


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(rest.source, "ROOT", tmp_path)
    monkeypatch.setattr(rest.source, "CACHE", tmp_path / "old")
    monkeypatch.setattr(rest, "CACHE", tmp_path / "extra")
    return rest.CACHE


def test_disjoint_requests_fill_group_with_short_final_chunk(monkeypatch):
    payload = bytes(range(30))
    buf = bytearray(14)
    requests = []

    def request(url, start, end):
        requests.append((start, end))
        return payload[start:end]

    monkeypatch.setattr(rest.source, "_range", request)
    monkeypatch.setattr(rest, "CHUNK", 5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        rest._download(pool, "url", 9, buf)
    assert buf == payload[9:23]
    assert sorted(requests) == [(9, 14), (14, 19), (19, 23)]


def test_retries_transient_errors_but_fails_fast_on_server_errors(monkeypatch):
    replies = iter((6, 28, ValueError("Wrong range length"), b"ok", 22))
    delays = []

    def request(url, start, end):
        reply = next(replies)
        if isinstance(reply, int):
            raise subprocess.CalledProcessError(reply, "curl")
        if isinstance(reply, ValueError):
            raise reply
        return reply

    monkeypatch.setattr(rest.source, "_range", request)
    monkeypatch.setattr(rest.time, "sleep", delays.append)
    assert rest._range("url", 10, 12) == b"ok"
    with pytest.raises(subprocess.CalledProcessError):
        rest._range("url", 10, 12)
    assert delays == [5, 15, 30]


def test_pairs_prefix_to_anchor_before_partial_next_wav(cache):
    labels = [_label(f"BAC009S{i:04d}W0001") for i in (1, 723, 2)]
    clips = [_wav(i) for i in range(3)]
    items = [len(w).to_bytes(4, "little") + w for w in clips]
    data = b"page".join(items) + items[-1][:-100]
    anchor = {"sha256": sha256(clips[2]).hexdigest(), "id": "BAC009S0002W0001", "text": "你好"}
    work = cache / "work"
    work.mkdir(parents=True)
    rows = list(rest._extract(work, 2, 1, 100, labels, data, 2, anchor))
    assert len(rows) == 1
    assert rows[0]["row"] == 100
    assert rows[0]["path"] == "extra/shard-02/1/BAC009S0001W0001.wav"
    assert [w.read_bytes() for w in work.glob("*.wav")] == [clips[0]]
    with pytest.raises(ValueError, match="Missing"):
        list(rest._extract(work, 2, 1, 100, labels, items[0], 2, anchor))
    with pytest.raises(ValueError, match="anchor"):
        list(rest._extract(work, 2, 1, 100, labels, data, 1, anchor))


def test_offline_shard_prefix_and_verification(cache, monkeypatch):
    previous = cache / "previous.wav"
    cache.mkdir()
    previous.write_bytes(_wav(0))
    old = {"id": "old", "path": "extra/previous.wav"}
    monkeypatch.setattr(rest, "_previous", lambda: {(0, 0): old})
    downloaded = []

    def fetch(shard, known, pool):
        downloaded.append(shard)
        for g in range(5):
            directory = rest._folder(shard) / str(g)
            directory.mkdir(parents=True)
            key = "old" if g == 0 else "dup" if g == 1 else f"{shard}-{g}"
            sample = (0, 1 + shard, 0, 3, 4 + shard)[g]
            wav = directory / (key + ".wav")
            wav.write_bytes(_wav(sample))
            row = {
                "id": key,
                "path": str(wav.relative_to(cache.parent)),
                "seconds": 0.1,
                "shard": shard,
                "revision": rest.source.REVISION,
                "speaker": "S0002",
                "split": "train",
                "text": "你好",
                "pcm_sha256": rest._pcm_digest(wav),
                "sha256": sha256(wav.read_bytes()).hexdigest(),
            }
            (directory / "manifest.jsonl").write_bytes(rest.more._manifest([row]))

    monkeypatch.setattr(rest, "_fetch", fetch)
    monkeypatch.setattr(rest, "HASHES", ())
    rest.prepare(1)
    rest.prepare(2)
    assert downloaded == [0, 1]
    files = [rest._folder(i) / "manifest.jsonl" for i in range(2)]
    hashes = [sha256(path.read_bytes()).hexdigest() for path in files]
    monkeypatch.setattr(rest, "HASHES", hashes)
    assert [r[3] for r in rest.records(1)] == ["dup", "0-3", "0-4"]
    assert [r[3] for r in rest.records()] == ["dup", "0-3", "0-4", "1-4"]
    with pytest.raises(ValueError, match="between"):
        rest.records(3)
    files[1].write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifest"):
        rest.records()
    row = json.loads(files[0].read_bytes().splitlines()[0])
    (cache.parent / row["path"]).write_bytes(_wav(9))
    with pytest.raises(ValueError, match="audio"):
        rest.records(1)
