"""Causal grouping, private audio staging and failure behavior without Kaldi data."""

import sys
import wave
from pathlib import Path

import pytest

from experiments.asr import kaldi_causal as causal


def test_acoustic_root_uses_the_matching_graph(tmp_path):
    assert causal.acoustic_root(tmp_path, "zh", "corpus") == tmp_path / "corpus/zh"
    assert causal.acoustic_root(tmp_path, "en", "deep") == tmp_path / "variants/en/deep/expand"
    for system in ("deep", "../en", "mmi"):
        with pytest.raises(ValueError, match="Unsupported"):
            causal.acoustic_root(tmp_path, "zh", system)


def test_explicit_order_not_file_order_or_other_speakers(tmp_path, monkeypatch):
    root = tmp_path / "model"
    graph = root / "exp/sat/graph_direct"
    graph.mkdir(parents=True)
    (graph / "words.txt").write_text("<eps> 0\nhello 1\n")
    feats = tmp_path / "feats.scp"
    feats.write_text("x /f:0\na /f:10\nb /f:20\nc /f:30\nd /f:40\n")
    seen = []

    def run(work, recipe, script):
        assert recipe == root and script == causal._DECODE
        assert (work / "selected").read_text() == "c /f:30\na /f:10\nb /f:20\nd /f:40\n"
        assert (work / "prefix").read_text() == "c c\na c a\nb c a b\nd d\n"
        assert not (work / "text").exists()
        (work / "hyp").write_text("a 1\nb 1\nc 1\nd 1\n")
        seen.append(work)

    monkeypatch.setattr(causal, "_run", run)
    assert causal.decode(root, feats, [["c", "a", "b"], ["d"]]) == {k: ["hello"] for k in "abcd"}
    assert not seen[0].exists()


@pytest.mark.parametrize(
    "groups",
    [[], [[]], ["abc"], [["a", "b", "c", "d"]], [["a"], ["a"]], [["a b"]], [[""]], [[1]]],
)
def test_reject_implicit_or_malformed_groups(groups):
    with pytest.raises(ValueError):
        causal._prefixes(groups)


def test_missing_and_duplicate_features(tmp_path):
    path = tmp_path / "feats.scp"
    for contents in ("b /f:0\n", "a /f:0\na /f:1\n", "a not-a-file |\n", "a /program |\n"):
        path.write_text(contents)
        with pytest.raises(ValueError):
            causal.decode(tmp_path, path, [["a"]])


def test_reject_missing_decoder_result(tmp_path, monkeypatch):
    graph = tmp_path / "exp/sat/graph_direct"
    graph.mkdir(parents=True)
    (graph / "words.txt").write_text("<eps> 0\n")
    features = tmp_path / "feats.scp"
    features.write_text("a /f:0\nb /f:1\n")
    monkeypatch.setattr(causal, "_run", lambda work, *_: (work / "hyp").write_text("a 0\n"))
    with pytest.raises(ValueError, match="Incomplete"):
        causal.decode(tmp_path, features, [["a", "b"]])


def _wav(path):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(3200))
    return path


@pytest.mark.parametrize("lang,n,expected", [("zh", 0, "你好"), ("en", 2, "hello there")])
def test_only_explicit_wavs_and_only_last_result(tmp_path, monkeypatch, lang, n, expected):
    history = [_wav(tmp_path / f"previous {i}.wav") for i in range(n)]
    current = _wav(tmp_path / "current |.wav")
    paths = [*history, current]
    keys = [f"clip-{i}" for i in range(len(paths))]
    visited = []

    def run(work, root, script, language):
        assert root == tmp_path / "scale" / lang and language == lang
        assert script == causal._FEATURES
        visited.append(work)
        assert (work / "wav.scp").read_text() == "".join(f"{k} {k}.wav\n" for k in keys)
        assert [(work / f"{k}.wav").resolve() for k in keys] == paths

    def decode(root, feats, groups):
        assert groups == [keys] and feats == visited[0] / "feats.scp"
        return {
            **{key: ["previous"] for key in keys},
            keys[-1]: ["你", "好"] if lang == "zh" else ["hello", "there"],
        }

    monkeypatch.setattr(causal, "_run", run)
    monkeypatch.setattr(causal, "decode", decode)
    assert causal.transcribe(lang, current, history=history, base=tmp_path) == expected
    assert not visited[0].exists()


def test_no_duplicate_current_wav_or_excess_history(tmp_path):
    current = _wav(tmp_path / "sample.wav")
    alias = tmp_path / "alias.wav"
    alias.symlink_to(current)
    with pytest.raises(ValueError, match="distinct"):
        causal.transcribe("zh", current, history=[alias])
    with pytest.raises(ValueError, match="two"):
        causal.transcribe("en", current, history=["a", "b", "c"])


def test_cli_history_is_oldest_first(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["causal", "en", "new.wav", "--history", "a.wav", "b.wav"])

    def transcribe(**args):
        assert args["wav"] == Path("new.wav")
        assert args["history"] == [Path("a.wav"), Path("b.wav")]
        return "ok"

    monkeypatch.setattr(causal, "transcribe", transcribe)
    causal.main()
    assert capsys.readouterr().out == "ok\n"
