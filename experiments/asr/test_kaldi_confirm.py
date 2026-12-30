"""Synthetic checks for selection, resuming, verification and Kaldi export."""

import json
import wave
from hashlib import sha256

import pytest

from experiments.asr import kaldi_confirm as confirm


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_balanced_selection_excludes_earlier_validation(lang):
    def key(i):
        if lang == "zh":
            return f"BAC009S{724 + i // 10:04d}W{121 + i % 10:04d}"
        return f"{1 + i // 10}-4-{i % 10:04d}"

    rows = [(key(i), i % 10) for i in range(400)]
    selected = confirm._select(lang, rows)
    assert selected == confirm._select(lang, rows)
    assert len(selected) == len(set(selected)) == 120
    used = set(confirm.validation._manifest())
    for speaker in range(40):
        available = [i for i in range(speaker * 10, speaker * 10 + 10) if (lang, i) not in used]
        chosen = [i for _, i, uid in selected if i // 10 == speaker and key(i) == uid]
        assert len(chosen) == 3
        for j, index in enumerate(chosen):
            assert index in available[j * len(available) // 3 : (j + 1) * len(available) // 3]


def test_locked_resume_and_offline_pcm(monkeypatch, tmp_path):
    rows = [(f"BAC009S0724W{i:04d}", i) for i in range(121, 127)]
    selected = confirm._select("zh", rows)
    total = {"zh": len(rows)}
    data = json.dumps((confirm.sentences.SOURCES, total, selected)).encode()
    monkeypatch.setattr(confirm, "CACHE", tmp_path)
    monkeypatch.setattr(confirm, "SIZES", {"zh": (100,)})
    monkeypatch.setattr(confirm.validation, "TOTALS", total)
    monkeypatch.setattr(confirm, "_select", lambda lang, rows: selected)
    monkeypatch.setattr(confirm, "_index", lambda *args: rows)
    with pytest.raises(ValueError, match="before audio download"):
        confirm.prepare()
    monkeypatch.setattr(confirm, "SOURCE_SHA256", sha256(data).hexdigest())
    pcm = b"\x01\x00"
    expected = [(l, i, key, "甲", sha256(pcm).hexdigest()) for l, i, key in selected]
    monkeypatch.setattr(confirm, "CORPUS_SHA256", sha256(json.dumps(expected).encode()).hexdigest())
    calls = []

    def fetch(folder, missing, *, zh_ids):
        assert (tmp_path / "manifest.json").read_bytes() == data
        calls.append(missing)
        for lang, i in missing:
            path = folder / f"{lang}-{i:04d}.wav"
            with wave.open(str(path), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", ""))
                out.writeframes(pcm)
            path.with_suffix(".json").write_text(json.dumps({"id": zh_ids[i], "text": "甲"}))
            if len(calls) == 1:
                raise TimeoutError

    monkeypatch.setattr(confirm.validation, "_download", fetch)
    with pytest.raises(TimeoutError):
        confirm.prepare()
    monkeypatch.setattr(confirm, "_index", lambda *args: pytest.fail("Unexpected metadata request"))
    confirm.prepare()
    confirm.prepare()
    assert calls == [confirm._manifest(), confirm._manifest()[1:]]
    records = confirm.records()
    assert [r[-1] for r in records] == [r[-1] for r in selected]
    path = records[0][0]
    path.write_bytes(path.read_bytes()[:-2] + b"\x03\x00")
    with pytest.raises(ValueError, match="kaldi_confirm"):
        confirm.records()
    (tmp_path / "manifest.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="manifest"):
        confirm.records()


def test_audit_and_isolated_adaptation(monkeypatch, tmp_path):
    rows = [(tmp_path / f"{i}.wav", "one", "en", f"1-1-{i}") for i in range(3)]
    monkeypatch.setattr(confirm, "SIZES", {"en": (100,)})
    monkeypatch.setattr(confirm, "records", lambda: rows)
    audit = confirm.kaldi_audit
    monkeypatch.setattr(audit.sentences, "_pcm_digest", lambda path: path.name)
    train = {"scale": audit.Inventory({"2-1-0"}, {"x"}, {"2"})}
    previous = {"validation": audit.Inventory({"1-1-4"}, {"y"}, {"1"})}
    monkeypatch.setattr(audit, "audit", lambda lang, base: (train, previous, None))
    confirm.export(tmp_path, audit=True)
    folder = tmp_path / "en/data/confirm"
    lines = (folder / "spk2utt").read_text().splitlines()
    assert len(lines) == 3 and all(len(line.split()) == 2 for line in lines)
    assert len({line.split()[0] for line in lines}) == 3
    train["scale"].speakers.add("1")
    with pytest.raises(ValueError, match="overlaps scale"):
        confirm.verify_disjoint(tmp_path)
    previous["validation"].pcm.add("1.wav")
    with pytest.raises(ValueError, match="Repeated evaluation"):
        confirm.verify_disjoint(tmp_path)
