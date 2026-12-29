"""Synthetic and offline checks for a fixed blind sample. No decoding."""

import json
import wave
from hashlib import sha256
from pathlib import Path

import pytest

from experiments.asr import kaldi_blind as blind


def test_precommitted_indices_and_sources():
    used = {item for subset in blind.EARLIER for item in subset._manifest()}
    selected = blind._manifest()
    assert len(used) == 620
    assert len(selected) == len(set(selected)) == 160
    assert used.isdisjoint(selected)
    assert sha256(json.dumps(selected).encode()).hexdigest() == (
        "e86f64e6fd2794f81ff342287a3b0dd643c4f7ecab9a33deb572e87413407b37"
    )
    for lang, total in [("zh", 7176), ("en", 2620)]:
        actual = [index for key, index in selected if key == lang]
        assert len(actual) == 80
        for i, index in enumerate(actual):
            target = (8 * i + 3) * total // 640
            assert target <= index < (i + 1) * total // 80
            assert all((lang, j) in used for j in range(target, index))


def test_lock_rejects_late_changes(monkeypatch):
    first = blind._manifest()[0]
    monkeypatch.setattr(blind, "EARLIER", (blind.sentences,))
    monkeypatch.setattr(blind.sentences, "_manifest", lambda: [first])
    with pytest.raises(ValueError, match="indices"):
        blind._manifest()
    with pytest.raises(ValueError, match="bin"):
        blind._sample({("zh", j) for j in range(7176 // 80)})


def test_resume_then_verify_offline(monkeypatch, tmp_path):
    items = [("zh", 33), ("zh", 123)]
    monkeypatch.setattr(blind, "CACHE", tmp_path)
    monkeypatch.setattr(blind, "_manifest", lambda: items)
    pcm = b"\x01\x00"
    expected = [(lang, i, str(i), "甲", sha256(pcm).hexdigest()) for lang, i in items]
    monkeypatch.setattr(blind, "CORPUS_SHA256", sha256(json.dumps(expected).encode()).hexdigest())
    calls = []

    def fetch(folder, missing):
        calls.append(missing)
        for lang, i in missing:
            path = folder / f"{lang}-{i:04d}.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(pcm)
            metadata = json.dumps({"text": "甲", "id": str(i)})
            path.with_suffix(".json").write_text(metadata)
            if len(calls) == 1:
                raise TimeoutError

    monkeypatch.setattr(blind.holdout, "_download", fetch)
    with pytest.raises(TimeoutError):
        blind.prepare()
    assert (tmp_path / "manifest.json").read_bytes() == blind._provenance(items)
    with pytest.raises(ValueError, match="resume"):
        blind._stage(items[::-1])
    blind.prepare()
    blind.prepare()
    assert calls == [items, items[1:]]
    assert len(blind.records()) == 2
    path = tmp_path / "zh-0033.wav"
    path.write_bytes(path.read_bytes()[:-2] + b"\x02\x00")
    with pytest.raises(ValueError, match="cache"):
        blind.records()


@pytest.mark.parametrize("source", (*blind.EARLIER, blind.aishell_train, blind.libri_train))
def test_id_and_pcm_audit(monkeypatch, source):
    monkeypatch.setattr(blind, "records", lambda: [(Path("alpha.wav"), "x", "en", "clip")])
    monkeypatch.setattr(blind.sentences, "_pcm_digest", lambda path: path.name)
    for earlier in (*blind.EARLIER, blind.aishell_train, blind.libri_train):
        monkeypatch.setattr(earlier, "records", list)
    assert blind.verify_disjoint() == blind.records()
    monkeypatch.setattr(source, "records", lambda: [(Path("other.wav"), "y", "z", "clip")])
    with pytest.raises(ValueError, match="sample ID"):
        blind.verify_disjoint()
    monkeypatch.setattr(source, "records", lambda: [(Path("alpha.wav"), "y", "z", "other")])
    with pytest.raises(ValueError, match="PCM"):
        blind.verify_disjoint()


def test_one_speaker_per_utterance(monkeypatch, tmp_path):
    rows = [
        (tmp_path / f"{lang}-{i}.wav", text, lang, f"original-{lang}-{i}")
        for lang, text in (("zh", "你好"), ("en", "Hello"))
        for i in range(2)
    ]
    monkeypatch.setattr(blind, "verify_disjoint", lambda: rows)
    blind.export(tmp_path)
    for lang in ("zh", "en"):
        folder = tmp_path / lang / "data/blind"
        groups = (folder / "spk2utt").read_text().splitlines()
        assert len(groups) == 2
        assert len({group.split()[0] for group in groups}) == 2
        assert all(len(group.split()) == 2 for group in groups)
        keys = [line.split("\t")[1] for line in (folder / "id_map.tsv").read_text().splitlines()]
        assert keys == [f"original-{lang}-{i}" for i in range(2)]
