import csv
import sys

import pytest

from experiments.asr import small_history_eval as history


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_only_earlier_recordings_are_passed_to_listen(tmp_path, monkeypatch, lang):
    package, work, output = tmp_path / "app.pyz", tmp_path / "cache", tmp_path / "out.csv"
    package.write_bytes(b"test")
    entries = []
    expected = []
    for speaker in range(100, 140):
        previous = []
        for i in range(3):
            key = f"{speaker}-1-{i:04}" if lang == "en" else f"BAC009S{speaker:04}W{i:04}"
            index = speaker * 3 + (2 - i)
            entries.append((lang, index, key))
            wav = tmp_path / f"{lang}-{index:04d}.wav"
            expected.append((wav, ()))
            if previous:
                expected.append((wav, tuple(previous)))
            previous.append(wav)
    text = "hello world" if lang == "en" else "你好"

    def record(command, **options):
        current, earlier = expected.pop(0)
        assert command[:8] == [
            sys.executable,
            "-I",
            package,
            "listen",
            lang,
            current,
            "--work",
            work,
        ]
        assert command[8:] == (["--history", *earlier] if earlier else [])
        return (text if earlier else "<unk>") + "\n"

    def references():
        assert not expected
        return [
            (tmp_path / f"{lang}-{i:04d}.wav", text, lang, key) for _, i, key in reversed(entries)
        ]

    monkeypatch.setattr(history.kaldi_confirm, "_lock", lambda: entries[::-1])
    monkeypatch.setattr(history.kaldi_confirm, "CACHE", tmp_path)
    monkeypatch.setattr(history.kaldi_confirm, "records", references)
    monkeypatch.setattr(history.subprocess, "check_output", record)
    monkeypatch.setattr(history.small_assets, "verify", lambda *_: ("ok", {}))
    monkeypatch.setattr(sys, "argv", list(map(str, ["test", lang, package, work, output])))
    history.main()
    with output.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 120
    assert [r["history"] for r in rows] == ["0", "1", "2"] * 40
    assert [r["replay"] for r in rows] == ["2", "0", "0"] * 40
    assert {r["isolated"] for r in rows} == {"2"}
    assert {r["sha256"] for r in rows} == {history.small_run._key(package)}


@pytest.mark.parametrize(
    "output,expected",
    [("\n", []), ("我<unk>你[noise]\n", ["我", "<unk>", "你", "[noise]"])],
)
def test_history_transcript_keeps_special_symbols(monkeypatch, output, expected):
    monkeypatch.setattr(history.subprocess, "check_output", lambda *a, **k: output)
    assert history._listen("app", "work", "zh", "now", ()) == expected


def test_extra_history_transcript_is_an_error(monkeypatch):
    monkeypatch.setattr(history.subprocess, "check_output", lambda *a, **k: "old\nnew\n")
    with pytest.raises(ValueError, match="current"):
        history._listen("app", "work", "en", "now", ("past",))
