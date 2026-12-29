import json
import wave
from hashlib import sha256
from io import BytesIO
from urllib.parse import parse_qs, urlparse

import pytest

from experiments.asr import sentences


def _wav(pcm, rate=16000):
    data = BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return data.getvalue()


def test_fixed_sample_indices():
    items = sentences._manifest()
    assert items == [
        (lang, i * size // 20) for lang, size in (("zh", 7176), ("en", 2620)) for i in range(20)
    ]
    assert len(set(items)) == 40


def test_prepare_and_verify_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr(sentences, "CACHE", tmp_path)
    monkeypatch.setattr(sentences, "_manifest", lambda: [("zh", 0), ("en", 131)])
    samples = {"zh": b"\x00\x00", "en": b"\x01\x00"}
    labels = {"zh": "甲乙", "en": "EXAMPLE"}
    assets = {}
    for lang, idx in sentences._manifest():
        dataset, config, revision, total = sentences.SOURCES[lang]
        url = f"{sentences.SERVER}/cached-assets/{dataset}/--/{revision}/--/{config}/test/{idx}/a"
        row = {"audio": [{"src": url}], "text": labels[lang]}
        if lang == "en":
            row["id"] = "fixture"
        body = {"num_rows_total": total, "rows": [{"row_idx": idx, "row": row}]}
        assets[dataset] = json.dumps(body).encode(), revision
        assets[url] = (_wav(samples[lang]) if lang == "zh" else b"fLaC"), None

    def get(url):
        if url in assets:
            return assets[url]
        query = parse_qs(urlparse(url).query)
        assert query["split"] == ["test"]
        assert query["length"] == ["1"]
        return assets[query["dataset"][0]]

    monkeypatch.setattr(sentences, "_get", get)
    monkeypatch.setattr(sentences, "_decode", lambda _, dst: dst.write_bytes(_wav(samples["en"])))
    with pytest.raises(FileNotFoundError, match="sentences"):
        sentences.records()
    with pytest.raises(ValueError, match="changed"):
        sentences.prepare()
    assert not list(tmp_path.iterdir())

    expected = [
        ("zh", 0, "zh-0000", labels["zh"], sha256(samples["zh"]).hexdigest()),
        ("en", 131, "fixture", labels["en"], sha256(samples["en"]).hexdigest()),
    ]
    monkeypatch.setattr(
        sentences, "CORPUS_SHA256", sha256(json.dumps(expected).encode()).hexdigest()
    )
    sentences.prepare()
    monkeypatch.setattr(sentences, "_get", lambda *_: pytest.fail("unexpected download"))
    sentences.prepare()
    wav = tmp_path / "zh-0000.wav"
    assert sentences.records() == [
        (wav, labels["zh"], "zh", "zh-0000"),
        (tmp_path / "en-0131.wav", labels["en"], "en", "fixture"),
    ]
    for altered in (_wav(samples["zh"], rate=8000), _wav(samples["en"])):
        wav.write_bytes(altered)
        with pytest.raises(ValueError, match="Invalid sentence"):
            sentences.records()
    wav.write_bytes(_wav(samples["zh"]))
    wav.with_suffix(".json").write_text('{"text":"altered","id":"zh-0000"}')
    with pytest.raises(ValueError, match="Invalid sentence"):
        sentences.records()


def test_reject_revision_change_before_audio_download(tmp_path, monkeypatch):
    monkeypatch.setattr(sentences, "_get", lambda url: (b"", "other revision"))
    with pytest.raises(ValueError, match="revision"):
        sentences._fetch(tmp_path, ("zh", 0))
    assert not list(tmp_path.iterdir())
