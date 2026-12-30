"""Offline checks of training-only row selection, transfer limits and resumption."""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest

from experiments.asr import libri_rest as rest


def test_groups_preserve_positions_across_old_and_held_rows(tmp_path, monkeypatch):
    # Two shards have four and three rows, with positions 2 and 3 held out.
    raw = b"1-2-0\tA\n1-2-1\tB\n2-3-0\tC\n3-1-1\tD\n3-1-2\tE\n"
    (tmp_path / "train.100.tsv").write_bytes(raw)
    monkeypatch.setattr(rest.source, "CACHE", tmp_path)
    monkeypatch.setattr(rest.source, "SOURCE_ROWS", 7)
    monkeypatch.setattr(rest.source, "SIZES", [20, 22])
    monkeypatch.setattr(rest.source, "SHA256", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(rest, "HELD_START", 2)
    monkeypatch.setattr(rest, "HELD_COUNT", 2)
    assert rest._groups({"1-2-0", "3-1-1"}) == {
        (0, 0): [(1, "1-2-1", "B")],
        (1, 0): [(4, "2-3-0", "C"), (6, "3-1-2", "E")],
    }
    monkeypatch.setattr(rest.source, "DEV_SPEAKER", "2")
    with pytest.raises(ValueError, match="development"):
        rest._groups(set())


def test_mixed_groups_request_only_missing_training_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(rest, "CACHE", tmp_path)
    seen = []

    def fetch(url, name):
        if not name.startswith("labels"):
            return b"fLaCsynthetic"
        params = parse_qs(urlparse(url).query)
        assert params["split"] == ["train.100"]
        start = int(params["offset"][0])
        length = int(params["length"][0])
        seen.append((start, length))
        rows = []
        for i in range(start, start + length):
            src = (
                f"{rest.SERVER}/cached-assets/{rest.DATASET}/--/{revision}/--/clean/"
                f"train.100/{i}/audio/audio.flac?signature=x"
            )
            row = {"id": f"1-2-{i}", "text": "WORD", "audio": [{"src": src}]}
            rows.append({"row_idx": i, "row": row})
        return json.dumps({"rows": rows})

    revision = rest.source.REVISION
    network = SimpleNamespace(get=fetch)
    rows = [(i, f"1-2-{i}", "WORD") for i in [0, 1, 4, 5]]
    (tmp_path / "1-2-4.flac").write_bytes(b"fLaCcached")
    with ThreadPoolExecutor(max_workers=1) as pool:
        rest._assets(rows, network, pool)
        rest._assets(rows, network, pool)
    assert seen == [(0, 2), (5, 1)]
    assert (tmp_path / "1-2-4.flac").read_bytes() == b"fLaCcached"
    revision = "changed"
    with pytest.raises(ValueError, match="asset"):
        list(rest._asset_urls(rows, network))


def test_exact_ranges_and_persistent_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(rest, "CACHE", tmp_path)
    monkeypatch.setattr(rest, "LIMIT", 5)

    def fetch(request, timeout):
        assert request.headers["Range"] == "bytes=1-3"
        reply = io.BytesIO(b"abc")
        reply.status = 206
        reply.headers = {"Content-Range": f"bytes 1-3/{size}"}
        return reply

    monkeypatch.setattr(rest, "urlopen", fetch)
    size = 5
    bounds = 1, 4, 5
    assert rest._Download().get(rest.SERVER, "one", bounds=bounds) == b"abc"
    assert rest._Download().used == 3
    with pytest.raises(ValueError, match="budget"):
        rest._Download().get(rest.SERVER, "two", bounds=bounds)
    size = 6
    with pytest.raises(ValueError, match="byte range"):
        rest._Download().get(rest.SERVER, "three", bounds=bounds)


def test_resume_columns_without_repeating_completed_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(rest.more, "CHUNK", 3)
    column = SimpleNamespace(dictionary_page_offset=5, total_compressed_size=8)
    source = b"0123456789abcdef"
    calls = []

    def fetch(url, name, *, bounds):
        a, b, _ = bounds
        calls.append((a, b))
        return source[a:b]

    path = tmp_path / "g00-01.bin"
    path.with_suffix(".8.part").write_bytes(source[8:11])
    with ThreadPoolExecutor(max_workers=1) as pool:
        rest._column(0, path, column, SimpleNamespace(get=fetch), pool)
        rest._column(0, path, column, SimpleNamespace(get=fetch), pool)
    assert calls == [(5, 8), (11, 13)]
    assert path.read_bytes() == source[5:13]


def test_manifest_and_audio_verification_with_synthetic_data(tmp_path, monkeypatch):
    monkeypatch.setattr(rest, "CACHE", tmp_path)
    monkeypatch.setattr(rest, "_audio", lambda *args: [b"fake"])
    key, text = "1-2-3", "ONE TWO"
    monkeypatch.setattr(rest.more, "_convert", lambda row: (key, text, b"\x01\x00" * 200))
    rows = [(0, key, text)]
    result = rest._extract((0, 0), rows, None, None)
    manifest = rest.more._manifest([result], set(), set())
    monkeypatch.setattr(rest, "MANIFEST_SHA256", hashlib.sha256(manifest).hexdigest())
    (tmp_path / "manifest.csv").write_bytes(manifest)
    wav = tmp_path / f"{key}.wav"
    assert rest.prepare() == [(wav, text, "1", key)]
    wav.write_bytes(wav.read_bytes()[:-2] + b"\0\0")
    with pytest.raises(ValueError, match="audio"):
        rest.records()
    rest._extract((0, 0), rows, None, None)
    assert len(rest.records()) == 1
    (tmp_path / "manifest.csv").write_bytes(manifest + b"\n")
    with pytest.raises(ValueError, match="manifest"):
        rest.records()


def test_throttled_requests_wait_without_charging_for_an_audio_transfer(tmp_path, monkeypatch):
    monkeypatch.setattr(rest, "CACHE", tmp_path)
    waits = []

    def fetch(request, timeout):
        if not waits:
            raise rest.HTTPError(request.full_url, 429, "busy", {"Retry-After": "80"}, None)
        reply = io.BytesIO(b"abc")
        reply.headers = {"Content-Length": "3"}
        return reply

    monkeypatch.setattr(rest, "urlopen", fetch)
    monkeypatch.setattr(rest.time, "sleep", waits.append)
    network = rest._Download()
    assert network.get(rest.SERVER, "sample") == b"abc"
    assert network.used == 3 and waits == [80]
