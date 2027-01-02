"""Exercise fresh WAV runs with a synthetic inventory and a stubbed subprocess."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pytest

from experiments.asr import mini_wav as batch


@pytest.fixture
def setup(tmp_path, monkeypatch):
    app, package, cache, wavs, out = (tmp_path / x for x in ("app", "setup", "cache", "wav", "out"))
    monkeypatch.setattr(batch, "COUNTS", {"en": 2, "zh": 1})
    for lang, n in batch.COUNTS.items():
        (wavs / lang).mkdir(parents=True)
        for i in range(n):
            (wavs / lang / f"{i:04d}.wav").write_bytes(f"{lang}-{i}".encode())
    source = Path(batch.__file__).with_name("mini")
    with ZipFile(app, "w") as z:
        for path in source.glob("*.py"):
            z.write(path, path.name)
    package.write_bytes(b"setup")
    monkeypatch.setattr(batch, "RUNNER", batch.digest(app))
    monkeypatch.setattr(batch, "RELEASE", batch.digest(package))
    cache.mkdir()
    flags = [batch.RELEASE, "test"]
    key, _ = batch.small_assets.inspect(cache, flags)
    (cache / ".ready").write_text(" ".join([*flags, key]))
    return app, package, cache, wavs, out


@pytest.mark.parametrize("change", ["missing", "extra", "renamed"])
def test_exact_inventory_before_start(setup, change):
    _, _, _, wavs, _ = setup
    if change == "extra":
        (wavs / "en/0002.wav").touch()
    else:
        target = "other.wav" if change == "renamed" else "0000.bak"
        (wavs / "en/0000.wav").rename(wavs / "en" / target)
    with pytest.raises(ValueError, match="exactly 2 en"):
        batch.inputs(wavs)


def test_isolated_decode_retries_only_failures_and_seals_rows(setup, monkeypatch):
    app, package, cache, wavs, out = setup
    calls = Counter()

    def invoke(args, *, cwd, text, capture_output, check):
        lang, wav = args[-2:]
        assert args == [sys.executable, "-IB", app, cache, lang, wav]
        assert text and capture_output and check
        assert not list(Path(cwd).iterdir())
        assert wav.parent == wavs / lang
        calls[wav] += 1
        if wav.name == "0001.wav" and calls[wav] < 3:
            raise subprocess.CalledProcessError(1, args, stderr="retry")
        return subprocess.CompletedProcess(args, 0, stdout=f"{lang} ok\n")

    monkeypatch.setattr(subprocess, "run", invoke)
    batch.run(*setup, jobs=2)
    expected = [("en", 0), ("en", 1), ("zh", 0)]
    assert calls == {wavs / lang / f"{i:04d}.wav": 3 if i else 1 for lang, i in expected}
    path = out / "predictions.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert sorted((r["lang"], r["index"], r["wav"], r["text"]) for r in rows) == [
        (lang, i, batch.digest(wavs / lang / f"{i:04d}.wav"), f"{lang} ok") for lang, i in expected
    ]
    start = json.loads((out / "start.json").read_text())
    assert start == batch.inventory(app, package, cache)
    assert json.loads((out / "complete.json").read_text()) == {
        **start,
        "counts": batch.COUNTS,
        "predictions_sha256": batch.digest(path),
        "jobs": 2,
    }
    with pytest.raises(FileExistsError):
        batch.run(*setup, jobs=1)


@pytest.mark.parametrize("failure", ["no newline", "extra\nline\n", "changed WAV", "changed setup"])
def test_incomplete_run_is_never_sealed(setup, monkeypatch, failure):
    _, package, _, _, out = setup

    def invoke(args, **kwargs):
        text = "ok\n"
        if args[-2] == "zh":
            if failure == "changed WAV":
                wav = args[-1]
                wav.write_bytes(wav.read_bytes() + b"x")
            elif failure == "changed setup":
                package.write_bytes(b"other")
            else:
                text = failure
        return subprocess.CompletedProcess(args, 0, stdout=text)

    monkeypatch.setattr(subprocess, "run", invoke)
    with pytest.raises((RuntimeError, ValueError), match="Incomplete|setup file"):
        batch.run(*setup, jobs=1)
    assert (out / "start.json").exists()
    assert not (out / "complete.json").exists()
