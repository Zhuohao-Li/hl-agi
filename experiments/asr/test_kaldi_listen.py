"""Exercise single-utterance transcription without a trained model or speech corpus."""

import os
import sys
import wave

import pytest

from experiments.asr import kaldi_listen as demo


def _wav(path, *, rate=16000, channels=1, width=2):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((channels, width, rate, 0, "NONE", ""))
        stream.writeframes(bytes(1600 * channels * width))
    return path


def _recipe(source, graph):
    for name in ("conf", "utils", "steps", "data/lang_books", "data/lang_dense", "data/lang_lm3"):
        (source / name).mkdir(parents=True)
    (source / "path.sh").touch()
    model = source / "exp/sat"
    graphdir = model / f"graph_{graph}"
    graphdir.mkdir(parents=True)
    for name in ("tree", "final.mdl", "final.alimdl", "final.mat", "splice_opts", "cmvn_opts"):
        (model / name).touch()
    (graphdir / "HCLG.fst").touch()
    (graphdir / "words.txt").write_text("<eps> 0\nTEST 1\n早上 2\n好 3\n<unk> 4\n#0 5\n")


@pytest.mark.parametrize(
    ("lang", "lm", "mbr", "expected"),
    [
        ("zh", "lm3", False, "早上好"),
        ("zh", "words", True, "早上好"),
        ("zh", "direct", True, "早上好"),
        ("zh", "dense", False, "早上好"),
        ("zh", "dense", True, "早上好"),
        ("en", "books", False, "test <unk>"),
        ("en", "books", True, "test <unk>"),
        ("en", "direct", False, "test <unk>"),
        ("en", "direct", True, "test <unk>"),
    ],
)
def test_sat_in_private_workspace(tmp_path, monkeypatch, lang, lm, mbr, expected):
    graph = lm if lm in ("words", "direct") else "lm3"
    source = tmp_path / lang
    _recipe(source, graph)
    wav = _wav(tmp_path / "one recording |.wav")
    original = set(source.rglob("*"))
    staged = []
    calls = []

    def features(root, language, split, nj):
        assert (language, split, nj) == (lang, "listen", 1)
        assert not (root / "data/listen/text").exists()
        utt, filename = (root / "data/listen/wav.scp").read_text().split()
        assert utt == demo._UTT and (root / filename).resolve() == wav
        assert (root / "exp/sat/final.mdl").resolve() == source / "exp/sat/final.mdl"
        staged.append(root)

    def write(directory):
        path = directory / "hyp.txt"
        ids = "2 3" if lang == "zh" else "[ 0 1 5 4 ]"
        path.write_text(f"{demo._UTT} {ids}\n")
        return path

    def decode(root, model, name, split, *, sat=False, reuse=False, lmwt, wip):
        assert root == staged[0]
        assert (model, split, lmwt, wip) == ("sat", "listen", 9, -1)
        assert (name, sat, reuse) == ((lm, False, True) if reuse else (graph, True, False))
        directory = root / f"exp/sat/decode_{name}_{split}"
        directory.mkdir(exist_ok=reuse)
        calls.append(name)
        return write(directory)

    def rescore(root, model, split, **kwargs):
        assert kwargs["lm"] == lm and (model, split) == ("sat", "listen")
        assert (root / f"data/lang_{lm}").is_dir()
        path = root / f"exp/sat/decode_{lm}_listen"
        path.mkdir()
        calls.append("rescore")
        return path

    def risk(directory, *, lmwt, wip, temperature):
        assert (lmwt, wip, temperature) == (9, -1, 1.5)
        assert directory.name == f"decode_{lm}_listen"
        calls.append("mbr")
        return write(directory)

    monkeypatch.setattr(demo.kaldi_recipe, "features", features)
    monkeypatch.setattr(demo.kaldi_decode, "decode", decode)
    monkeypatch.setattr(demo.kaldi_rescore, "rescore", rescore)
    monkeypatch.setattr(demo.kaldi_mbr, "decode", risk)
    result = demo.transcribe(
        lang, wav, base=tmp_path, lm=lm, lmwt=9, wip=-1, mbr=mbr, temperature=1.5 if mbr else 1
    )
    assert result == expected
    assert calls[0] == graph
    assert ("rescore" in calls) == (lm in ("books", "dense"))
    assert calls[-1] == ("mbr" if mbr else lm)
    assert not staged[0].exists()
    assert set(source.rglob("*")) == original


@pytest.mark.parametrize("settings", [{"channels": 2}, {"width": 1}, {"rate": 8000}])
def test_rejects_wrong_audio_before_invoking_recipes(tmp_path, settings):
    wav = _wav(tmp_path / "input.wav", **settings)
    with pytest.raises(ValueError, match="PCM16"):
        demo.transcribe("zh", wav, base=tmp_path)


@pytest.mark.parametrize(
    "options", [{"lm": "books"}, {"lmwt": 0}, {"temperature": 2}, {"wip": float("nan")}]
)
def test_rejects_incompatible_options(options):
    with pytest.raises(ValueError):
        demo.transcribe("zh", "unused.wav", **options)


def test_cli_prints_only_transcript(monkeypatch, capfd):
    def transcribe(**kwargs):
        assert kwargs["lm"] == "lm3"
        os.write(1, b"Kaldi output\n")
        os.write(2, b"Kaldi diagnostic\n")
        return "hello"

    monkeypatch.setattr(demo, "transcribe", transcribe)
    monkeypatch.setattr(sys, "argv", ["kaldi_listen", "en", "unused.wav"])
    demo.main()
    assert capfd.readouterr() == ("hello\n", "")
