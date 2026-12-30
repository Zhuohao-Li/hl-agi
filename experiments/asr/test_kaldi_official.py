"""Only synthetic audio and metadata. No network, corpus or recognizer needed."""

import hashlib
import io
import json
import wave
from types import SimpleNamespace

import pytest

from experiments.asr import kaldi_official as official


def test_pinned_test_files_and_historical_partition():
    assert [official.sentences.SOURCES[l][-1] for l in ("en", "zh")] == [2620, 7176]
    assert sum(s[1] for group in official.SHARDS.values() for s in group) == 1506812306
    for lang, shards in official.SHARDS.items():
        assert all("test" in name and len(bytes.fromhex(h)) == 32 for name, _, h in shards)
        samples = [{i for l, i in source._manifest() if l == lang} for source in official.EARLIER]
        assert list(map(len, samples)) == [20, 50, 100, 100, 40, 80]
        assert len(set.union(*samples)) == 390


def test_resume_one_range_and_reuse_verified_file(monkeypatch, tmp_path):
    monkeypatch.setattr(official, "CACHE", tmp_path)
    data = b"abcdef"
    shard = ("clean/test/0000.parquet", len(data), hashlib.sha256(data).hexdigest())
    target = tmp_path / "parquet" / shard[0]
    target.parent.mkdir(parents=True)
    target.with_suffix(".part").write_bytes(data[:2])
    calls = []

    def fetch(request, *, timeout):
        calls.append(request.get_header("Range"))
        assert official.sentences.SOURCES["en"][2] in request.full_url
        response = io.BytesIO(data[2:])
        response.status = 206
        response.headers = {"Content-Range": "bytes 2-5/6"}
        return response

    monkeypatch.setattr(official, "urlopen", fetch)
    with pytest.raises(FileNotFoundError):
        official._source("en", shard)
    for _ in range(2):
        assert official._source("en", shard, download=True).read_bytes() == data
    assert calls == ["bytes=2-5"]
    target.write_bytes(b"abcdefg")
    with pytest.raises(ValueError, match="size"):
        official._source("en", shard, download=True)
    target.write_bytes(b"abcXef")
    with pytest.raises(ValueError, match="SHA-256"):
        official._source("en", shard, download=True)
    assert len(calls) == 1


def test_server_ignoring_range_never_consumes_body(monkeypatch, tmp_path):
    response = io.BytesIO(b"should not be read")
    response.status = 200
    monkeypatch.setattr(official, "urlopen", lambda *a, **kw: response)
    path = tmp_path / "data.part"
    with pytest.raises(ValueError, match="byte range"):
        official._download("https://example.org/official", path, 8)
    assert path.read_bytes() == b""


def test_aishell_id_duration_and_wav():
    data = io.BytesIO()
    pcm = b"\x01\x00" * 160
    with wave.open(data, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(pcm)
    key = official.kaldi_audit.identify("zh", "zh-0000")[0]
    row = {
        "audio": {"path": key + ".wav", "bytes": data.getvalue()},
        "duration": 0.01,
        "text": "甲乙",
    }
    assert official._convert("zh", 0, row) == (key, "甲乙", pcm)
    with pytest.raises(ValueError, match="row order"):
        official._convert("zh", 1, row)
    with pytest.raises(ValueError, match="duration"):
        official._convert("zh", 0, row | {"duration": 1.0})
    row["audio"]["bytes"] = data.getvalue()[:-2]
    with pytest.raises(ValueError, match="truncated"):
        official._convert("zh", 0, row)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setattr(official, "CACHE", tmp_path)
    monkeypatch.setitem(official.sentences.SOURCES, "en", ("dummy", "clean", "pin", 2))
    items = [("3-4-0", "YOU’RE here!", b"\x01\x00"), ("3-4-1", "OK", b"\x02\x00")]
    monkeypatch.setattr(official, "_source_rows", lambda lang: iter(items))
    monkeypatch.setitem(
        official.CORPUS_SHA256, "en", hashlib.sha256(official._extract("en")).hexdigest()
    )
    digest = hashlib.sha256(items[0][2]).hexdigest()
    sample = [("prior", 0, "3-4-0", ["you're", "here"], digest)]
    monkeypatch.setitem(official.SAMPLE_SHA256, "en", official._digest(sample))
    old = SimpleNamespace(
        __name__="example.prior",
        _manifest=lambda: [("en", 0)],
        records=lambda: [(tmp_path / "en/0000.wav", "you're HERE", "en", "3-4-0")],
    )
    monkeypatch.setattr(official, "EARLIER", (old,))
    return items


def test_verify_offline_and_export_each_utterance_independently(tiny, tmp_path, monkeypatch):
    rows = official.prepare("en")
    assert len(rows) == 2
    assert official.audit("en") == (2, 1)
    monkeypatch.setattr(official, "_source_rows", lambda _: pytest.fail("read source again"))
    assert official.prepare("en") == official.records("en") == rows
    assert official.export(tmp_path / "root", "en") == (2, 2)
    folder = tmp_path / "root/en/data/official"
    assert [r.split(maxsplit=1)[1] for r in (folder / "text").read_text().splitlines()] == [
        "you're here",
        "ok",
    ]
    assert {s.split()[1] for s in (folder / "id_map.tsv").read_text().splitlines()} == {
        "3-4-0",
        "3-4-1",
    }
    assert len({s.split()[1] for s in (folder / "utt2spk").read_text().splitlines()}) == 2
    path = rows[1][0]
    path.write_bytes(path.read_bytes()[:-2] + b"\x05\x00")
    with pytest.raises(ValueError, match="PCM"):
        official.records("en")


@pytest.mark.parametrize("field", [0, 2])
def test_duplicate_id_or_pcm_not_published(tiny, tmp_path, field):
    changed = list(tiny[1])
    changed[field] = tiny[0][field]
    tiny[1] = tuple(changed)
    with pytest.raises(ValueError, match="Duplicate"):
        official.prepare("en")
    assert not (tmp_path / "en").exists()


def test_sample_mismatch_and_unsampled_corruption(tiny, tmp_path, monkeypatch):
    with monkeypatch.context() as changed:
        changed.setitem(official.SAMPLE_SHA256, "en", "different")
        with pytest.raises(ValueError, match="sample"):
            official.prepare("en")
    official.prepare("en")
    tiny[1] = (tiny[1][0], "different", tiny[1][2])
    with pytest.raises(ValueError, match="pinned source"):
        official.audit("en")
    manifest = tmp_path / "en/manifest.json"
    metadata = json.loads(manifest.read_bytes())
    metadata[-1][1][1] = "tamper"
    manifest.write_text(json.dumps(metadata))
    manifest.with_suffix(".sha256").write_text(hashlib.sha256(manifest.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="manifest"):
        official.records("en")


def test_cross_language_pcm_collision(tiny, monkeypatch):
    monkeypatch.setattr(official, "EARLIER", ())
    for lang in ("en", "zh"):
        monkeypatch.setitem(official.SAMPLE_SHA256, lang, official._digest([]))
    monkeypatch.setitem(official.sentences.SOURCES, "zh", ("mock", "default", "pin", 1))
    official.prepare("en")
    tiny[:] = [("BAC009S0764W0121", "乙", tiny[0][2])]
    monkeypatch.setitem(
        official.CORPUS_SHA256, "zh", hashlib.sha256(official._extract("zh")).hexdigest()
    )
    official.prepare("zh")
    with pytest.raises(ValueError, match="across languages"):
        official.records()


def test_partial_http_retry_uses_only_missing_suffix(tmp_path, monkeypatch):
    path = tmp_path / "shard.part"
    calls = []

    def fetch(request, *, timeout):
        calls.append(request.get_header("Range"))
        start, body = (0, b"ab") if len(calls) == 1 else (2, b"cdef")
        response = io.BytesIO(body)
        response.status = 206
        response.headers = {"Content-Range": f"bytes {start}-5/6"}
        return response

    monkeypatch.setattr(official, "urlopen", fetch)
    monkeypatch.setattr(official.time, "sleep", lambda x: None)
    official._download("https://example.org/official", path, 6)
    assert path.read_bytes() == b"abcdef"
    assert calls == ["bytes=0-5", "bytes=2-5"]


def test_wrong_size_or_empty_normalized_reference(tiny):
    with pytest.raises(ValueError, match="number"):
        official._manifest("en", [("3-1-0", "one", "aa")])
    with pytest.raises(ValueError, match="Empty normalized"):
        official._manifest("en", [("3-1-0", "one", "aa"), ("3-1-1", "...", "bb")])
