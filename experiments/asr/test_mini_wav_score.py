"""Score new transcripts only after checking every item and the run digest."""

import csv
import json
import wave

import pytest

from experiments.asr import mini_wav as run
from experiments.asr import mini_wav_score as score


def test_hypotheses_keep_unknowns_and_noise():
    assert score.hypothesis("it's <unk> [noise]", "en") == ["it's", "<unk>", "[noise]"]
    assert score.hypothesis("你<unk>好[noise]", "zh") == ["你", "<unk>", "好", "[noise]"]


def seal(folder, rows):
    start = {"package_sha256": run.RELEASE, "runner_sha256": run.RUNNER}
    (folder / "start.json").write_text(json.dumps(start))
    path = folder / "predictions.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    meta = dict(start, predictions_sha256=run.digest(path), counts=run.COUNTS)
    (folder / "complete.json").write_text(json.dumps(meta))


@pytest.fixture
def predicted(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "COUNTS", {"en": 2, "zh": 1})
    data = {"en": [], "zh": []}
    rows = []
    for i, (lang, key, text, label) in enumerate(
        [
            ("en", "1-1-1", "It is fine", "it is fine"),
            ("en", "1-1-2", "", "Wait!"),
            ("zh", "BAC009S0901W0001", "新<unk>", "新年"),
        ]
    ):
        path = tmp_path / f"{i}.wav"
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(bytes([i, 0]) * 160)
        rows.append({"lang": lang, "index": len(data[lang]), "wav": run.digest(path), "text": text})
        data[lang].append((path, label, lang, key))
    monkeypatch.setattr(score.kaldi_official, "records", data.__getitem__)
    monkeypatch.setattr(score.kaldi_breakdown, "partitions", lambda *_: {"1-1-2": "legacy"})
    return rows


def test_original_wav_report_handles_unordered_outputs_and_empty_text(predicted, tmp_path):
    seal(tmp_path, reversed(predicted))
    out = tmp_path / "out"
    data = score.report(tmp_path, out)
    assert data == json.loads((out / "results.json").read_text())
    report = data["results"]
    assert report["en"]["all"]["error_rate"] == 0.25
    assert report["en"]["all"]["mean_per_clip"] == 0.5
    assert report["en"]["new"]["exact"] == 1
    assert report["zh"]["all"]["error_rate"] == 0.5
    with (out / "speakers.csv").open() as f:
        assert sum(int(row["final"]) for row in csv.DictReader(f)) == 2
    assert "It is fine" not in "".join(p.read_text() for p in out.iterdir())
    terminal = score.summary(dict(data, lines=42, package_bytes=1_234_567, cache_bytes=9_750_000))
    assert [" ".join(row.split()) for row in terminal.splitlines()] == [
        "25.00% WER LibriSpeech test-clean 2 WAVs",
        "50.00% CER AISHELL-1 test 1 WAV",
        "",
        "42 lines ASR decoder on Kaldi + OpenFst",
        "1.23 MB setup package → 9.8 MB cache",
    ]


def test_unsealed_modified_or_repeated_predictions_never_scored(predicted, tmp_path):
    with pytest.raises(FileNotFoundError):
        score.predictions(tmp_path)
    for bad in (predicted[:-1], predicted + [predicted[0]], [dict(predicted[0], index=-1)]):
        seal(tmp_path, bad)
        with pytest.raises(ValueError):
            score.predictions(tmp_path)
    seal(tmp_path, predicted)
    (tmp_path / "predictions.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="digest"):
        score.predictions(tmp_path)


def test_wav_replaced_after_decode(predicted, tmp_path):
    seal(tmp_path, predicted)
    (tmp_path / "0.wav").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Wrong WAV"):
        score.report(tmp_path, tmp_path / "out")


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_published_raw_wav_counts(lang):
    from pathlib import Path

    root = Path(__file__).parent / "compact-scores/9.36MB/fresh-wav"
    data = json.loads((root / "results.json").read_text())
    assert data["runner_sha256"] == run.RUNNER and data["package_sha256"] == run.RELEASE
    assert data["counts"] == run.COUNTS
    results = data["results"][lang]
    assert results["manifest_sha256"] == score.kaldi_official.CORPUS_SHA256[lang]

    def read(filename):
        with (root / filename).open() as stream:
            return [r for r in csv.DictReader(stream) if r["lang"] == lang]

    for sample in ("all", "new"):
        rows = [
            {"final": int(r["edits"]), "reference": int(r["reference"])}
            for r in read("histogram.csv")
            if sample == "all" or r["sample"] == "new"
            for _ in range(int(r["recordings"]))
        ]
        measured = score.measure(rows)
        assert len(rows) == run.COUNTS[lang] - (390 if sample == "new" else 0)
        assert measured == pytest.approx(results[sample])
        speakers = [r for r in read("speakers.csv") if sample == "all" or r["sample"] == "new"]
        for field, total in [
            ("final", "edits"),
            ("reference", "reference"),
            ("clips", "recordings"),
        ]:
            assert sum(int(r[field]) for r in speakers) == measured[total]
