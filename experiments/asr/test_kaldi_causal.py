"""Causal grouping, private audio staging and failure behavior without Kaldi data."""

import gzip
import sys
import wave
from pathlib import Path

import pytest

from experiments.asr import kaldi_causal as causal


def test_acoustic_root_uses_the_matching_graph(tmp_path):
    assert causal.acoustic_root(tmp_path, "zh", "corpus") == tmp_path / "corpus/zh"
    assert causal.acoustic_root(tmp_path, "en", "deep") == tmp_path / "variants/en/deep/expand"
    assert causal.acoustic_root(tmp_path, "en", "wide") == tmp_path / "wide/en"
    expanded = causal.acoustic_root(tmp_path, "en", "wide", fourgram=True)
    assert expanded == tmp_path / "variants/en/wide/expand"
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


@pytest.mark.parametrize("fourgram", [False, True])
@pytest.mark.parametrize("lang,n,expected", [("zh", 0, "你好"), ("en", 2, "hello there")])
def test_only_explicit_wavs_and_only_last_result(
    tmp_path, monkeypatch, lang, n, expected, fourgram
):
    history = [_wav(tmp_path / f"previous {i}.wav") for i in range(n)]
    current = _wav(tmp_path / "current |.wav")
    paths = [*history, current]
    keys = [f"clip-{i}" for i in range(len(paths))]
    visited = []

    def run(work, root, script, language):
        folder = "variants/en/expand" if lang == "en" and fourgram else f"scale/{lang}"
        assert root == tmp_path / folder and language == lang
        assert script == causal._FEATURES
        visited.append(work)
        assert (work / "wav.scp").read_text() == "".join(f"{k} {k}.wav\n" for k in keys)
        assert [(work / f"{k}.wav").resolve() for k in keys] == paths

    def decode(root, feats, groups, **options):
        assert options == {"lang": lang, "fourgram": fourgram}
        assert groups == [keys] and feats == visited[0] / "feats.scp"
        return {
            **{key: ["previous"] for key in keys},
            keys[-1]: ["你", "好"] if lang == "zh" else ["hello", "there"],
        }

    monkeypatch.setattr(causal, "_run", run)
    monkeypatch.setattr(causal, "decode", decode)
    assert (
        causal.transcribe(lang, current, history=history, base=tmp_path, fourgram=fourgram)
        == expected
    )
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
    args = ["causal", "en", "new.wav", "--history", "a.wav", "b.wav", "--fourgram"]
    monkeypatch.setattr(sys, "argv", args)

    def transcribe(**args):
        assert args["wav"] == Path("new.wav")
        assert args["history"] == [Path("a.wav"), Path("b.wav")]
        assert args["fourgram"] is True
        return "ok"

    monkeypatch.setattr(causal, "transcribe", transcribe)
    causal.main()
    assert capsys.readouterr().out == "ok\n"


@pytest.fixture
def final_lattice(tmp_path, monkeypatch):
    features = tmp_path / "feats.scp"
    features.write_text("a /a:0\nb /b:0\n")
    visited = []

    def run(work, root, script):
        assert script == causal._LATTICE
        assert script.startswith(causal._ACOUSTIC)
        assert causal._DECODE.startswith(causal._ACOUSTIC)
        assert "gmm-rescore-lattice" in causal._ACOUSTIC
        assert "lattice-mbr-decode" not in script and "lmrescore" not in script
        assert (work / "prefix").read_text() == "a a\nb a b\n"
        (work / "lat.1.gz").write_bytes(gzip.compress(b"final"))
        visited.append(work.resolve())

    monkeypatch.setattr(causal, "_run", run)
    return features, visited


def test_mandarin_final_lattice_only(tmp_path, monkeypatch, final_lattice):
    features, visited = final_lattice

    def rescore(root, source, output):
        assert root == tmp_path and output.parent.resolve() == visited[-1]
        assert source.resolve().is_relative_to(visited[-1])
        assert (source / "num_jobs").read_text() == "1\n"
        assert gzip.decompress((source / "lat.1.gz").read_bytes()) == b"final"
        output.write_bytes(b"new")
        return output

    def decode(root, archive, lmwt, temperature):
        assert (lmwt, temperature) == (18, 1.5)
        assert archive.read_bytes() == b"new"
        return {"a": ["甲"], "b": ["乙"]}

    monkeypatch.setattr(causal.kaldi_charlm, "rescore", rescore)
    monkeypatch.setattr(causal.kaldi_charlm, "decode", decode)
    actual = causal.decode(tmp_path, features, [["a", "b"]], lang="zh", fourgram=True)
    assert actual == {"a": ["甲"], "b": ["乙"]}
    assert not visited[-1].exists()
    monkeypatch.setattr(causal.kaldi_charlm, "decode", lambda *a, **kw: {"a": []})
    with pytest.raises(ValueError, match="Incomplete"):
        causal.decode(tmp_path, features, [["a", "b"]], lang="zh", fourgram=True)
    assert not visited[-1].exists()


def test_english_private_fourgram_recipe(tmp_path, monkeypatch, final_lattice):
    features, visited = final_lattice
    root = tmp_path / "recipe"
    graph = root / "exp/sat/graph_direct"
    books, new = root / "data/lang_books", root / "data/lang_fourgram"
    for directory in (graph, books, new):
        directory.mkdir(parents=True)
        (directory / "words.txt").write_text("<eps> 0\nHELLO 1\n")
    (root / "path.sh").write_text("")
    (books / "G.fst").write_bytes(b"old")
    (new / "G.carpa").write_bytes(b"fourgram")

    def run(private, script, *args):
        assert private == visited[-1]
        if script.startswith("fstproject"):
            assert args[0].resolve() == books / "G.fst"
            args[1].write_bytes(b"projected")
        else:
            assert script == causal.kaldi_full._RESCORE
            source, old, model, target = args
            assert gzip.decompress(source.read_bytes()) == b"final"
            assert old.read_bytes() == b"projected" and model.resolve() == new / "G.carpa"
            assert target.resolve().is_relative_to(private)
            target.write_bytes(gzip.compress(b"rescored"))

    def mbr(folder, *, lmwt):
        assert lmwt == 18 and folder.is_relative_to(visited[-1])
        assert gzip.decompress((folder / "lat.1.gz").read_bytes()) == b"rescored"
        result = folder / "hyp_mbr.txt"
        result.write_text("a 1\nb 1 1\n")
        return result

    monkeypatch.setattr(causal.kaldi_full, "_run", run)
    monkeypatch.setattr(causal.kaldi_mbr, "decode", mbr)
    actual = causal.decode(root, features, [["a", "b"]], lang="en", fourgram=True)
    assert actual == {"a": ["hello"], "b": ["hello", "hello"]}
    assert not visited[-1].exists()
    assert list(graph.parent.iterdir()) == [graph]
    (new / "words.txt").write_text("mismatch 1\n")
    with pytest.raises(ValueError, match="Incompatible word IDs"):
        causal.decode(root, features, [["a", "b"]], lang="en", fourgram=True)
    assert not visited[-1].exists()
    with pytest.raises(ValueError, match="zh or en"):
        causal.decode(root, features, [["a", "b"]], fourgram=True)
