"""Contract tests for bilingual inference from the three standalone source files."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from experiments.asr.mini import __main__ as mini


def test_mini_does_not_require_project_imports(tmp_path):
    source = Path(mini.__file__).parent
    output = subprocess.check_output(
        [sys.executable, "-I", source, "--help"], cwd=tmp_path, text=True
    )
    assert "cache" in output and "{en,zh}" in output


def test_broken_transforms_are_not_treated_as_identity():
    for text in ["", "s [ 1 2", "s [ 1 ]", "s [ " + "nan " * 1640 + "]"]:
        with pytest.raises(ValueError):
            mini.adapted(text)


def test_posterior_consensus_validates_before_rescoring():
    line = "s [ 0 0.6 1 0.4 ] [ 2 0.55 3 0.45 ]"
    assert mini.consensus(line, [2], lambda bins: bins[1][1]) == (3, 0.45)
    with pytest.raises(ValueError, match="leaders"):
        mini.consensus(line, [1, 2], None)
    for malformed in ["s [ ]", "s [ 1 ]", "s [ 1 nan ]", "s [ 1 -1 ]", "s [ -1 1 ]"]:
        with pytest.raises(ValueError):
            mini.consensus(malformed, [], None)


@pytest.mark.parametrize(
    ("lang", "words", "text"), [("en", ["a", "b"], "a b"), ("zh", ["你", "好"], "你好")]
)
@pytest.mark.parametrize("changed", [True, False])
def test_transcribe_routes_by_actual_speaker_transform(tmp_path, lang, words, text, changed):
    (tmp_path / ".ready").write_text(f"{mini.PACKAGE} en zh single-zh native assets=digest")
    wav = tmp_path / "a.wav"
    wav.touch()
    matrix = np.eye(40, 41)
    if changed:
        matrix[2, 1] = 0.01
    with (
        patch.object(mini, "search", return_value=tmp_path / "decode") as search,
        patch.object(subprocess, "run") as run,
        patch.object(mini, "rescore", return_value={"speaker-000001": words}) as score,
    ):
        run.return_value.stdout = ("spk [ " + " ".join(map(str, matrix.flat)) + " ]").encode()
        assert mini.transcribe(tmp_path, lang, wav) == text
        folder = tmp_path / ("decode" if changed else "decode.si")
        work = search.call_args.args[-1]
        score.assert_called_once_with(tmp_path, lang, [folder / "lat.1.gz"], changed, work)
        assert not work.exists()


def test_wrong_model_never_runs_native_code(tmp_path):
    (tmp_path / ".ready").write_text("other en zh single-zh native")
    with patch.object(mini, "search") as search, pytest.raises(ValueError, match="release"):
        mini.transcribe(tmp_path, "en", tmp_path / "missing.wav")
    search.assert_not_called()
