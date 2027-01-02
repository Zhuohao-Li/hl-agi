"""Check the bilingual search boundary without Kaldi or acoustic models."""

import subprocess
import wave
from unittest.mock import patch

import pytest

from experiments.asr.mini.search import environment, search


def _write(wav, channels=1, width=2, rate=16000, frames=160):
    with wave.open(str(wav), "wb") as stream:
        stream.setparams((channels, width, rate, 0, "NONE", ""))
        stream.writeframes(bytes(frames * channels * width))


@pytest.mark.parametrize("options", [{"rate": 8000}, {"channels": 2}, {"width": 1}, {"frames": 0}])
def test_bad_pcm_never_staged(tmp_path, options):
    wav = tmp_path / "clip.wav"
    _write(wav, **options)
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(ValueError, match="PCM16"):
        search(tmp_path, "zh", wav, work)
    assert not list(work.iterdir())


def test_invalid_language_and_damaged_wav(tmp_path):
    wav = tmp_path / "input.wav"
    with pytest.raises(ValueError, match="en or zh"):
        search(tmp_path, "fr", wav, tmp_path)
    wav.write_bytes(b"RIFF")
    with pytest.raises(ValueError, match="Invalid WAV"):
        search(tmp_path, "en", wav, tmp_path)
    _write(wav)
    wav.write_bytes(wav.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Truncated"):
        search(tmp_path, "en", wav, tmp_path)


@pytest.mark.parametrize(
    ("lang", "root"), [("en", "variants/en/deep/expand"), ("zh", "context/zh")]
)
def test_private_search_pipeline(tmp_path, lang, root):
    cache = tmp_path / "native cache"
    source = cache / "kaldi" / root
    wav = tmp_path / "speech $(echo hello); one |.wav"
    _write(wav)
    work = tmp_path / "private work"
    work.mkdir()
    with patch.object(subprocess, "run") as run:
        assert search(cache, lang, wav, work) == work / "exp/sat/decode_direct_listen"
    assert (work / "clip.wav").readlink() == wav
    assert (work / "conf").readlink() == source / "conf"
    for name in ("final.mat", "final.alimdl", "final.mdl", "graph_direct"):
        assert (work / "exp/sat" / name).readlink() == source / "exp/sat" / name
    env = environment(cache)
    assert env["PATH"].split(":")[0] == str(cache / "native/bin")
    assert env["LC_ALL"] == "C"
    (args,) = run.call_args.args
    script = args[2]
    assert wav.name not in script and "speaker-000001 clip.wav" in script
    run.assert_called_once_with(
        ["/bin/bash", "-c", script, "search", lang],
        cwd=work,
        env=env,
        check=True,
        stderr=subprocess.PIPE,
    )
    subprocess.run(["/bin/bash", "-n", "-c", script], check=True)
