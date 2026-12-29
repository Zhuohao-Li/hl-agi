import struct
import subprocess
import sys
import wave
import zlib
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from experiments.asr import balance, pack_pocket, pocket


def test_reproducible_source_only():
    data = pack_pocket.archive()
    assert data == pack_pocket.archive()
    names = ("pocket", "listen", "balance", "variants", "robust_costs")
    sources = {f"asr/{name}.py": pack_pocket.SOURCE / f"{name}.py" for name in names}
    with ZipFile(BytesIO(data)) as app:
        assert app.namelist() == sorted([*sources, "asr/__init__.py", "__main__.py"])
        for member in app.infolist():
            assert member.compress_type == ZIP_DEFLATED
            assert member.date_time == (1980, 1, 1, 0, 0, 0)
        for name, source in sources.items():
            assert app.read(name) == source.read_bytes()


def test_english_variants_are_balanced_before_search(monkeypatch):
    labels = ["it", "and", "a", "a bit"]
    paths = [tuple(range(n)) for n in (6, 9, 3, 12)]
    original = np.array([20.0, 30.0, 40.0, 50.0])
    model = "en", (), labels, paths, original
    monkeypatch.setattr(pocket.robust_costs, "costs", lambda *a, **k: None)

    def search(cost, words, penalty):
        assert words[:4] == paths and paths[0][:-3] in words[4:]
        expected = balance.penalties("en", labels, original)
        np.testing.assert_array_equal(penalty[:4], expected)
        assert penalty[4] == expected[0]
        return [3, 4]

    assert pocket.predict(model, None, search) == ["a", "bit", "it"]


def _write_wav(path, samples):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 8000, len(samples), "NONE", ""))
        wav.writeframes(np.asarray(samples, "<i2").tobytes())


def _run(directory, app, *args):
    # Ignore PYTHONPATH and invoke the copied archive outside the checkout.
    return subprocess.check_output(
        [sys.executable, "-I", app, *args], cwd=directory, text=True, encoding="utf8"
    )


def test_pocket_copy_with_synthetic_voice(tmp_path):
    (tmp_path / "pocket.pyz").write_bytes(pack_pocket.archive())
    # Equal emission costs. With exactly three frames one word fits, and
    # Mandarin rebalancing makes the zero-cost entry cheaper than silence.
    acoustic = struct.pack("<HHH", 1, 4, 39) + bytes(4 * 40)
    voice = struct.pack("<2sI", b"zh", len(acoustic)) + acoustic
    voice += struct.pack("<BBh", 3, 1, 0) + "好".encode() + bytes([0])
    (tmp_path / "voice.hlc").write_bytes(b"HLC1" + zlib.compress(voice))
    _write_wav(tmp_path / "example.wav", np.zeros(360))
    assert _run(tmp_path, "pocket.pyz", "voice.hlc", "example.wav") == "好\n"


@pytest.mark.parametrize("lang,label", [("en", "1"), ("zh", "大学")])
def test_command_copy_learns_without_external_assets(tmp_path, lang, label):
    data = pack_pocket.archive("commands")
    assert data == pack_pocket.archive("commands")
    (tmp_path / "commands.pyz").write_bytes(data)
    _write_wav(tmp_path / "tone.wav", 10000 * np.sin(2 * np.pi * 210 * np.arange(3200) / 8000))
    args = ("commands.pyz", "--lang", lang, "tone.wav", "--memory", "voice.bin")
    result = _run(tmp_path, *args, "--correct", label)
    assert "updated=1" in result
    assert 0 < (tmp_path / "voice.bin").stat().st_size <= 8192
    assert f"combined={label}" in _run(tmp_path, *args)
