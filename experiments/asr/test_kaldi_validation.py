"""Offline validation checks using synthetic audio and source metadata."""

import io
import json
import wave
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from experiments.asr import kaldi_validation as validation


def test_manifest_fixed_before_download():
    rows = validation._manifest()
    assert rows == [
        (lang, (2 * i + 1) * total // 72)
        for lang, total in (("zh", 14326), ("en", 2703))
        for i in range(36)
    ]
    assert sha256(json.dumps(rows).encode()).hexdigest() == (
        "fca02ced9c4cf597b0d2a5c10fcbd0a19f9ab48c90a86aba8a2a56fcccf029ad"
    )
    assert len(set(validation._ZH_IDS.values())) == 36


def _wav():
    out = io.BytesIO()
    with wave.open(out, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(b"\x01\x00")
    return out.getvalue()


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_validation_only_and_fingerprint(monkeypatch, tmp_path, lang):
    index = validation._indices(validation.TOTALS[lang])[0]
    dataset, config, revision, _ = validation.sentences.SOURCES[lang]
    server = validation.sentences.SERVER
    url = f"{server}/cached-assets/{dataset}/--/{revision}/--/{config}/validation/{index}/audio"
    key = validation._ZH_IDS[index] if lang == "zh" else "12-34-56"
    row = {"text": "speech", "audio": [{"src": url}]}
    if lang == "en":
        row["id"] = key
    payload = {
        "num_rows_total": validation.TOTALS[lang],
        "rows": [{"row_idx": index, "row": row}],
    }

    def get(request):
        if request == url:
            return _wav(), None
        args = parse_qs(urlsplit(request).query)
        assert args["split"] == ["validation"] and args["offset"] == [str(index)]
        return json.dumps(payload).encode(), revision

    monkeypatch.setattr(validation.sentences, "_get", get)
    monkeypatch.setattr(validation, "CACHE", tmp_path)
    monkeypatch.setattr(validation, "_manifest", lambda: [(lang, index)])
    fingerprint = [(lang, index, key, "speech", sha256(b"\x01\x00").hexdigest())]
    digest = sha256(json.dumps(fingerprint).encode()).hexdigest()
    monkeypatch.setattr(validation, "CORPUS_SHA256", digest)
    validation.prepare()
    path = tmp_path / f"{lang}-{index:04d}.wav"
    assert validation.records() == [(path, "speech", lang, key)]
    row["audio"][0]["src"] = url.replace("/validation/", "/test/")
    with pytest.raises(ValueError, match="URL"):
        validation._fetch(tmp_path, [(lang, index)])
    path.with_suffix(".json").write_text('{"id":"changed","text":"speech"}')
    with pytest.raises(ValueError, match="kaldi_validation"):
        validation.records()


@pytest.mark.parametrize("source", validation.EARLIER)
def test_no_repeated_ids_or_audio(monkeypatch, tmp_path, source):
    row = (Path("sound.wav"), "speech", "en", "original")
    monkeypatch.setattr(validation, "CACHE", tmp_path / "validation")
    monkeypatch.setattr(validation, "records", lambda: [row])
    monkeypatch.setattr(validation.sentences, "_pcm_digest", lambda path: path.name)
    for module in validation.EARLIER:
        monkeypatch.setattr(module, "records", list)
    assert validation.verify_disjoint() == [row]
    for duplicate in [(Path("other.wav"), "", "", "original"), (row[0], "", "", "other")]:
        monkeypatch.setattr(source, "records", lambda item=duplicate: [item])
        with pytest.raises(ValueError, match="overlaps"):
            validation.verify_disjoint()


def test_expanded_training_pcm_and_duplicate_dev_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(validation, "CACHE", tmp_path / "validation")
    monkeypatch.setattr(validation, "EARLIER", ())
    folder = tmp_path / "libri_more"
    folder.mkdir()
    (folder / "training.wav").write_bytes(_wav())
    sample = tmp_path / "selection.wav"
    sample.write_bytes(_wav())
    row = sample, "speech", "en", "original"
    monkeypatch.setattr(validation, "records", lambda: [row])
    with pytest.raises(ValueError, match="overlaps"):
        validation.verify_disjoint()
    monkeypatch.setattr(validation, "records", lambda: [row, row])
    with pytest.raises(ValueError, match="Duplicate"):
        validation.verify_disjoint()


def test_separate_adaptation_ids(monkeypatch, tmp_path):
    rows = [
        (tmp_path / "a.wav", "A", "en", "1-2-3"),
        (tmp_path / "b.wav", "B", "en", "1-2-4"),
        (tmp_path / "c.wav", "中文", "zh", "BAC009S0724W0339"),
    ]
    monkeypatch.setattr(validation, "verify_disjoint", lambda: rows)
    validation.export(tmp_path)
    out = tmp_path / "en/data/validation"
    lines = (out / "spk2utt").read_text().splitlines()
    assert len(lines) == 2 and all(len(line.split()) == 2 for line in lines)
    assert (tmp_path / "zh/data/validation/id_map.tsv").read_text().endswith("BAC009S0724W0339\n")
