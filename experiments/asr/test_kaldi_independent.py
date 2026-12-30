"""The per-WAV feature path must never read reference data or execute WAV scripts."""

import wave

import pytest

from experiments.asr import kaldi_independent as independent


@pytest.fixture
def example(tmp_path):
    audio = tmp_path / "same.wav"
    with wave.open(str(audio), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(8000))
    data = tmp_path / "data"
    data.mkdir()
    (data / "wav.scp").write_text(f"b {audio}\na {audio}\n")
    (data / "spk2utt").write_text("s1 a\ns2 b\n")
    (data / "utt2spk").write_text("a s1\nb s2\n")
    config = tmp_path / "mfcc.conf"
    config.write_text("--use-energy=false\n")
    return data, tmp_path / "out", config


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("wav.scp", "a echo 1 |\nb /value.wav\n"),
        ("wav.scp", "a local.wav\nb /value.wav\n"),
        ("wav.scp", "a one.wav\na two.wav\n"),
        ("spk2utt", "s1 a b\n"),
        ("utt2spk", "a s1\nb s1\n"),
    ],
)
def test_invalid_sources_do_not_start_processes(example, name, value, monkeypatch):
    data, dest, config = example
    (data / name).write_text(value)
    monkeypatch.setattr(independent.subprocess, "run", lambda *a, **kw: pytest.fail("started"))
    with pytest.raises(ValueError):
        independent.prepare(data, dest, config)
    assert not dest.exists()


@pytest.mark.skipif(
    not (independent.BIN / "compute-mfcc-feats").exists(), reason="Requires local Kaldi"
)
def test_same_wav_at_different_positions_has_identical_features_and_cmvn(example):
    data, dest, config = example
    independent.prepare(data, dest, config)
    independent.verify(dest)
    for name in ("feats", "cmvn"):
        scp = independent._table(dest / f"{name}.scp")
        (a, start), (b, middle) = [v.rsplit(":", 1) for v in scp.values()]
        assert a == b == str(dest / f"{name}.ark")
        archive = (dest / f"{name}.ark").read_bytes()
        # Two equal-length keys, each followed by a space and a Kaldi object.
        assert archive[int(start) : int(middle) - int(start)] == archive[int(middle) :]
    with pytest.raises(FileExistsError):
        independent.prepare(data, dest, config)
    for name in ("feats.scp", "feats.ark", "cmvn.scp", "cmvn.ark", "source.sha256"):
        path = dest / name
        prior = path.read_bytes()
        path.write_bytes(prior + b"x")
        with pytest.raises(ValueError, match="changed independent"):
            independent.verify(dest)
        path.write_bytes(prior)
    independent.verify(dest)
    assert independent.prepare(data, dest, config, reuse=True) == dest
    original = config.read_bytes()
    config.write_text("--use-energy=true\n")
    with pytest.raises(ValueError, match="Changed"):
        independent.prepare(data, dest, config, reuse=True)
    config.write_bytes(original)
    with (data.parent / "same.wav").open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"\x01")
    with pytest.raises(ValueError, match="Changed"):
        independent.prepare(data, dest, config, reuse=True)


@pytest.mark.skipif(
    not (independent.BIN / "compute-kaldi-pitch-feats").exists(), reason="Requires local Kaldi"
)
def test_pitch_noise_is_per_wav_and_pitch_config_bound_to_reuse(example):
    data, dest, config = example
    pitch = config.with_name("pitch.conf")
    pitch.write_text("--sample-frequency=16000\n")
    independent.prepare(data, dest, config, pitch_config=pitch)
    rows = independent._table(dest / "feats.scp")
    first, second = [int(v.rsplit(":", 1)[1]) for v in rows.values()]
    ark = (dest / "feats.ark").read_bytes()
    # A compressed Kaldi matrix stores its column count after min, range and rows.
    assert ark[first : first + 5] == b"\0BCM "
    assert int.from_bytes(ark[first + 17 : first + 21], "little") == 16
    assert ark[first : second - first] == ark[second:]
    assert independent.prepare(data, dest, config, pitch_config=pitch, reuse=True) == dest
    with pytest.raises(ValueError, match="Changed"):
        independent.prepare(data, dest, config, reuse=True)
    pitch.write_text("--sample-frequency=16000\n--min-f0=75\n")
    with pytest.raises(ValueError, match="Changed"):
        independent.prepare(data, dest, config, pitch_config=pitch, reuse=True)
