"""Validate chronological scoring and split isolation without using any corpus audio."""

import csv
from io import StringIO

import numpy as np
import pytest

from experiments.asr import commands, score_commands


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_verified_balanced_splits(monkeypatch, lang):
    dataset = score_commands.fsdd if lang == "en" else score_commands.mswc
    rows = []
    for word in commands.WORDS[lang]:
        if lang == "en":
            parts = list(range(50)) * 6
        else:
            parts = ["enroll"] * 10 + ["dev"] * 5 + ["test"] * 10
        rows.extend(((word, i), word, "speaker", part) for i, part in enumerate(parts))
    monkeypatch.setattr(dataset, "records", lambda: rows)
    dev = score_commands.stream(lang, "dev")
    test = score_commands.stream(lang, "test")
    assert len(dev) == (300 if lang == "en" else 50)
    assert len(test) == (300 if lang == "en" else 100)
    assert not set(dev).intersection(test)
    assert dev == score_commands.stream(lang, "dev")
    assert test == score_commands.stream(lang, "test")
    parts = {path: part for path, _, _, part in rows}
    assert {parts[p] for p, _ in dev} == (set(range(45, 50)) if lang == "en" else {"dev"})
    assert {parts[p] for p, _ in test} == (set(range(5)) if lang == "en" else {"test"})
    rows.append(rows[0] if lang == "en" else rows[-1])
    with pytest.raises(ValueError, match="split"):
        score_commands.stream(lang, "test")


def test_score_from_scratch_then_correct(monkeypatch, capsys):
    samples = np.sin(np.arange(3600) * 0.16)
    rows = [("a", "1"), ("b", "1"), ("c", "2"), ("d", "2")]
    monkeypatch.setattr(score_commands, "stream", lambda lang, split: rows)
    monkeypatch.setattr(score_commands.acoustic, "read_wav", lambda _: samples)
    monkeypatch.setattr(commands, "rules", lambda *_: [(1.0, "1"), (2.0, "2")])
    for _ in range(2):
        score_commands.main(["--lang", "en"])
        out, stats = capsys.readouterr()
        data = list(csv.DictReader(StringIO(out)))
        assert [r["templates"] for r in data] == ["", "1", "1", "2"]
        assert [r["combined"] for r in data] == ["1", "1", "1", "2"]
        assert [r["first"] for r in data] == ["1", "0", "1", "0"]
        assert [r["updated"] for r in data] == ["1", "0", "1", "0"]
        assert "rules correct=2/4 (50.00%) first=1/2 updates=0 bytes=0" in stats
        assert "templates correct=2/4 (50.00%) first=0/2" in stats
        assert "combined correct=3/4 (75.00%) first=1/2" in stats
        assert f"bytes={data[-1]['memory_bytes']}" in stats


def test_budget_enforced(monkeypatch):
    monkeypatch.setattr(score_commands, "BUDGET", 1)
    monkeypatch.setattr(score_commands.acoustic, "read_wav", lambda _: np.sin(np.arange(3600)))
    with pytest.raises(ValueError, match="budget"):
        score_commands.run("en", "dev", [("a", "1")], csv.writer(StringIO()))
