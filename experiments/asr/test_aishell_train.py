import io
import json
import wave
from hashlib import sha256

import pytest

from experiments.asr import aishell_train as aishell


def _wav():
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", ""))
        wav.writeframes(bytes(3200))
    return stream.getvalue()


def test_only_complete_length_prefixed_wavs_are_selected():
    wav = _wav()
    item = len(wav).to_bytes(4, "little") + wav
    assert list(aishell._clips(item[6:] + item + b"page" + item)) == [wav, wav]
    assert list(aishell._clips(b"xxxx" + wav)) == []
    with pytest.raises(ValueError, match="Truncated"):
        list(aishell._clips(item[:-1]))


def test_audio_duration_and_source_name_checked_before_write(tmp_path):
    label = {"audio": {"path": "BAC009S0003W0458.wav"}, "duration": 1, "text": "你好"}
    with pytest.raises(ValueError, match="alignment"):
        aishell._save(tmp_path, 0, 0, label, _wav())
    label["audio"]["path"] = "../wrong.wav"
    with pytest.raises(ValueError, match="Invalid"):
        aishell._save(tmp_path, 0, 0, label, _wav())
    assert not list(tmp_path.iterdir())


def test_offline_records_detect_audio_text_and_split_changes(monkeypatch, tmp_path):
    monkeypatch.setattr(aishell, "ROOT", tmp_path)
    monkeypatch.setattr(aishell, "CACHE", tmp_path)
    label = {"audio": {"path": "BAC009S0003W0458.wav"}, "duration": 0.1, "text": "你好"}
    row = aishell._save(tmp_path, 0, 0, label, _wav())
    manifest = tmp_path / "manifest.jsonl"

    def publish():
        data = json.dumps(row).encode()
        manifest.write_bytes(data)
        monkeypatch.setattr(aishell, "MANIFEST_SHA256", sha256(data).hexdigest())

    publish()
    aishell.prepare()
    path = tmp_path / "BAC009S0003W0458.wav"
    assert aishell.records() == [(path, "你好", "S0003", "BAC009S0003W0458")]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="audio"):
        aishell.records()
    manifest.write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifest"):
        aishell.records()
    row["split"] = "test"
    publish()
    with pytest.raises(ValueError, match="train split"):
        aishell.records()
