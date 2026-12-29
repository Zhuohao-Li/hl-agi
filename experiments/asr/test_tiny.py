"""Check the standalone reader and writer against the NumPy implementation."""

import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from experiments.asr import acoustic, book, tiny


def clip(path, hz=190, frames=3200, rate=8000):
    t = np.arange(frames) / rate
    # A rising tone, an internal gap and a weak overtone exercise all 13 tracks.
    x = np.sin(2 * np.pi * (hz * t + 75 * t**2)) + 0.2 * np.cos(2 * np.pi * 2 * hz * t)
    x[(t > 0.12) & (t < 0.17)] = 0
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes((x * 24000).astype("<i2").tobytes())
    return path


@pytest.mark.parametrize("length", [3120, 3240])
def test_same_acoustics_and_quantization(tmp_path, length):
    path = clip(tmp_path / "test.wav", frames=length)
    expected = acoustic.features(acoustic.read_wav(path))
    compact = tiny.features(tiny.read_wav(path))
    np.testing.assert_array_equal(compact, expected)
    assert tiny.pack(compact) == book.pack(expected)
    vector = tiny.vector(tiny.pack(compact), len(compact))
    np.testing.assert_array_equal(
        vector, book.normalize(book.unpack(book.pack(expected), len(expected)))
    )


def test_interoperability_and_relabel(tmp_path):
    path = tmp_path / "voice.bin"
    rng = np.random.default_rng(12)

    def sample(n):
        return rng.integers(-127, 128, (n, 13), dtype=np.int8)

    full = book.Book()
    example = sample(17)
    full.teach("hello", example, "en")
    full.save(path)
    for length in range(10, 22):
        code = sample(length)
        tiny.teach(path, "开灯", code.tolist(), "粤语")
        full.teach("开灯", code, "粤语")
    tiny.teach(path, "你好", example.tolist(), "普通话")
    full.teach("你好", example, "普通话")
    assert path.read_bytes() == full.dump()
    assert book.Book.load(path).rank(example)[0] == ("你好", 0)
    for tag in ("", "粤语", "普通话", "en"):
        query = sample(15)
        assert tiny.rank(tiny.load(path), query.tolist(), tag) == full.rank(query, tag)


def test_standalone_teach_and_predict_with_site_packages_disabled(tmp_path):
    path = tmp_path / "voice.bin"
    wav = clip(tmp_path / "one.wav")
    command = [sys.executable, "-I", "-S", tiny.__file__, str(path), str(wav)]
    subprocess.run([*command, "--teach", "one", "--tag", "en-george"], check=True)
    assert subprocess.check_output(command, text=True).strip() == "one"
    assert subprocess.check_output([*command, "--tag", "en"], text=True).strip() == "one"
    code = acoustic.features(acoustic.read_wav(wav))
    assert book.Book.load(path).rank(code, "en") == [("one", 0)]
    assert Path(tiny.__file__).stat().st_size < 10_000


def test_bad_book_cannot_be_overwritten(tmp_path):
    path = tmp_path / "voice.bin"
    for data in (b"wrong", b"HLV1\x00", b"HLV1\x01\x00\x00\x02\x00A"):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            tiny.teach(path, "new", [[0] * 13] * 2)
        assert path.read_bytes() == data


def test_unsupported_audio(tmp_path):
    with pytest.raises(ValueError):
        tiny.read_wav(clip(tmp_path / "wide.wav", rate=16000))
    with pytest.raises(ValueError):
        tiny.features([0] * 1000)
