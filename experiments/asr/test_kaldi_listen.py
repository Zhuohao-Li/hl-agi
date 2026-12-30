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


@pytest.mark.parametrize("mode", ["lm3", "scaled"])
def test_cli_prints_only_transcript(monkeypatch, capfd, mode):
    def transcribe(**kwargs):
        assert kwargs["lm"] == mode
        os.write(1, b"Kaldi output\n")
        os.write(2, b"Kaldi diagnostic\n")
        return "hello"

    monkeypatch.setattr(demo, "transcribe", transcribe)
    monkeypatch.setattr(sys, "argv", ["kaldi_listen", "en", "unused.wav", "--lm", mode])
    demo.main()
    assert capfd.readouterr() == ("hello\n", "")


@pytest.mark.parametrize(
    ("lang", "module"), [("zh", demo.kaldi_context), ("en", demo.kaldi_fusion)]
)
def test_fixed_hl_pipeline_reads_only_its_own_lattices(tmp_path, monkeypatch, lang, module):
    source = tmp_path / lang
    _recipe(source, "lm3")
    (source / "exp/sat/graph_words").mkdir()
    (source / "data/lang_words").mkdir()
    (tmp_path / "voxforge").mkdir()
    calls = []
    monkeypatch.setattr(demo.kaldi_recipe, "features", lambda *a: calls.append("mfcc"))
    monkeypatch.setattr(demo.kaldi_decode, "decode", lambda r, m, g, s, sat: calls.append(g))
    monkeypatch.setattr(demo.kaldi_rescore, "rescore", lambda r, m, s, lm: calls.append(lm))
    monkeypatch.setattr(demo.kaldi_vox, "decode", lambda *a: calls.append("vox"))

    def predict(root, split):
        assert not (root / "data/listen/text").exists()
        assert split == "listen"
        if lang == "en":
            assert (root.parent / "voxforge").resolve() == tmp_path / "voxforge"
        return {demo._UTT: ["ok"]}

    monkeypatch.setattr(module, "predict", predict)
    wav = _wav(tmp_path / "demo.wav")
    assert demo.transcribe(lang, wav, base=tmp_path, lm="hl") == "ok"
    assert calls == ["mfcc", "lm3"] + (["dense", "words"] if lang == "zh" else ["books", "vox"])
    with pytest.raises(ValueError, match="fixed"):
        demo.transcribe(lang, wav, lm="hl", wip=1)


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_ensemble_matches_benchmark_choices(tmp_path, monkeypatch, lang):
    source = tmp_path / lang
    _recipe(source, "direct")
    for part in ("exp/sat/graph_lm3", "exp/sat/graph_words", "data/lang_large"):
        (source / part).mkdir()
    (tmp_path / "voxforge").mkdir()
    calls = []
    monkeypatch.setattr(demo.kaldi_recipe, "features", lambda *a: None)
    monkeypatch.setattr(demo.kaldi_decode, "decode", lambda r, m, g, s, sat: calls.append(g))
    monkeypatch.setattr(demo.kaldi_rescore, "rescore", lambda r, m, s, lm: calls.append(lm))
    monkeypatch.setattr(demo.kaldi_large, "rescore", lambda *a: calls.append("large"))
    monkeypatch.setattr(demo.kaldi_vox, "decode", lambda *a: calls.append("vox"))

    def fusion(root, split, large):
        assert large and split == "listen"
        return {demo._UTT: ["two", "words"]}

    monkeypatch.setattr(demo.kaldi_fusion, "predict", fusion)

    def predict(root, lang, split, lm, params=(12, 0, 0)):
        assert params == {"direct": (12, 0, 0), "words": (15, 0, 0), "dense": (12, -0.5, 0)}[lm]
        return {demo._UTT: ["听" if lm == "direct" else "说"]}

    monkeypatch.setattr(demo.kaldi_compare, "predict", predict)
    out = demo.transcribe(lang, _wav(tmp_path / "sample.wav"), base=tmp_path, lm="ensemble")
    assert out == ("说" if lang == "zh" else "two words")
    assert calls == (
        ["direct", "lm3", "words", "dense"] if lang == "zh" else ["direct", "large", "vox"]
    )


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_scaled_listen_stages_only_the_frozen_languages_inputs(tmp_path, monkeypatch, lang):
    source = tmp_path / "scale" / lang
    _recipe(source, "direct")
    (source / "data/lang_full").mkdir()
    (source.parent / "voxforge").mkdir()
    calls = []
    monkeypatch.setattr(demo.kaldi_recipe, "features", lambda *args: None)
    monkeypatch.setattr(demo.kaldi_decode, "decode", lambda *args, **kw: calls.append("direct"))
    monkeypatch.setattr(demo.kaldi_full, "rescore", lambda *args: calls.append("full"))
    monkeypatch.setattr(demo.kaldi_vox, "decode", lambda *args: calls.append("vox"))
    monkeypatch.setattr(demo.kaldi_vox_adapt, "decode", lambda *args: calls.append("adapt"))

    def predict(root, split, language):
        assert (root / "exp/sat/final.mdl").resolve() == source / "exp/sat/final.mdl"
        assert not (root / "data/listen/text").exists()
        assert (split, language) == ("listen", lang)
        return {demo._UTT: ["one", "two"]}

    monkeypatch.setattr(demo.kaldi_scaled, "predict", predict)
    wav = _wav(tmp_path / "one.wav")
    result = demo.transcribe(lang, wav, base=tmp_path, lm="scaled")
    assert result == ("one two" if lang == "en" else "onetwo")
    assert calls == (["direct", "full", "vox", "adapt"] if lang == "en" else ["direct"])
    assert not (source / "data/listen").exists()
    with pytest.raises(ValueError, match="fixed"):
        demo.transcribe(lang, wav, base=tmp_path, lm="scaled", wip=1)


@pytest.mark.parametrize("mode", ["gated", "news"])
def test_mandarin_adaptation_routing_is_private(tmp_path, monkeypatch, mode):
    source = tmp_path / "scale/zh"
    _recipe(source, "direct")
    (source / "exp/sat/graph_words").mkdir()
    (source / "data/lang_words").mkdir()
    calls = []
    monkeypatch.setattr(demo.kaldi_recipe, "features", lambda *a: None)
    monkeypatch.setattr(demo.kaldi_decode, "decode", lambda r, m, g, s, sat: calls.append(g))

    def predict(root, split):
        assert split == "listen"
        assert not (root / "data/listen/text").exists()
        assert (root / "exp/sat/graph_words").is_symlink() == (mode == "news")
        return {demo._UTT: ["测", "试"]}

    monkeypatch.setattr(demo.kaldi_news if mode == "news" else demo.kaldi_gate, "predict", predict)
    path = _wav(tmp_path / "audio.wav")
    assert demo.transcribe("zh", path, base=tmp_path, lm=mode) == "测试"
    assert calls == (["direct", "words"] if mode == "news" else ["direct"])
    with pytest.raises(ValueError):
        demo.transcribe("en", path, base=tmp_path, lm=mode)


def test_expansion_uses_its_own_word_table_and_shared_voxforge(tmp_path, monkeypatch):
    source = tmp_path / "variants/en/expand"
    _recipe(source, "direct")
    (source / "data/lang_full").mkdir()
    (tmp_path / "voxforge").mkdir()
    monkeypatch.setattr(demo.kaldi_recipe, "features", lambda *a: None)
    monkeypatch.setattr(demo.kaldi_decode, "decode", lambda *a, **kw: None)
    monkeypatch.setattr(demo.kaldi_full, "rescore", lambda *a: None)
    monkeypatch.setattr(demo.kaldi_vox, "decode", lambda *a: None)
    monkeypatch.setattr(demo.kaldi_vox_adapt, "decode", lambda *a: None)

    def predict(root, split, lang):
        assert (root / "data/lang_full").resolve() == source / "data/lang_full"
        assert (root.parent / "voxforge").resolve() == tmp_path / "voxforge"
        assert (root / "exp/sat/graph_direct").resolve() == source / "exp/sat/graph_direct"
        return {demo._UTT: ["more", "words"]}

    monkeypatch.setattr(demo.kaldi_scaled, "predict", predict)
    wav = _wav(tmp_path / "sample.wav")
    assert demo.transcribe("en", wav, base=tmp_path, lm="expanded") == "more words"


def test_mandarin_fourgram_keeps_the_standard_adaptation_threshold(tmp_path, monkeypatch):
    source = tmp_path / "wide/zh"
    _recipe(source, "direct")
    monkeypatch.setattr(demo.kaldi_recipe, "features", lambda *args: None)
    calls = []
    monkeypatch.setattr(demo.kaldi_decode, "decode", lambda *args, **kw: calls.append(kw))

    def predict(work, split, cache):
        assert cache == tmp_path.parent / "asr/kaldi_charlm"
        assert (work / "data/lang_dense").resolve() == source / "data/lang_dense"
        assert not (work / "data/listen/text").exists()
        return {demo._UTT: ["早", "上", "好"]}

    monkeypatch.setattr(demo.kaldi_charlm, "predict", predict)
    wav = _wav(tmp_path / "new.wav")
    assert demo.transcribe("zh", wav, base=tmp_path, lm="charlm", system="wide") == "早上好"
    assert calls == [{"sat": True}]
    for lm, system in [("charlm", "deep"), ("gated", "wide"), ("charlm", "../foo")]:
        with pytest.raises(ValueError, match="acoustic model"):
            demo.transcribe("zh", wav, base=tmp_path, lm=lm, system=system)


@pytest.mark.parametrize(
    "system,folder", [("deep", "variants/en/deep/expand"), ("tree", "tree/en")]
)
def test_english_fourgram_stages_the_right_vocabulary(tmp_path, monkeypatch, system, folder):
    source = tmp_path / folder
    _recipe(source, "direct")
    (source / "data/lang_fourgram").mkdir()
    (tmp_path / "voxforge").mkdir()
    calls = []
    monkeypatch.setattr(demo.kaldi_recipe, "features", lambda *a: None)
    monkeypatch.setattr(demo.kaldi_decode, "decode", lambda *a, **kw: None)
    monkeypatch.setattr(demo.kaldi_vox, "decode", lambda *args: None)
    monkeypatch.setattr(demo.kaldi_vox_adapt, "decode", lambda *args: None)

    def rescore(root, split, *, fourgram):
        assert (root / "data/lang_fourgram").resolve() == source / "data/lang_fourgram"
        assert (root / "data/lang_books").resolve() == source / "data/lang_books"
        calls.append((split, fourgram))

    def blend(self, sources):
        assert {s.graph: w for s, w in sources.items()} == {"fourgram": 2, "vox": 1, "adapt": 1}
        return {demo._UTT: ["test"]}

    monkeypatch.setattr(demo.kaldi_full, "rescore", rescore)
    monkeypatch.setattr(demo.kaldi_fusion._Session, "blend", blend)
    wav = _wav(tmp_path / "english.wav")
    assert demo.transcribe("en", wav, base=tmp_path, lm="fourgram", system=system) == "test"
    assert calls == [("listen", True)]


@pytest.mark.parametrize("primary", [None, "wide", "corpus", "context"])
def test_mandarin_blend_shares_only_current_clip_features(tmp_path, monkeypatch, primary):
    for system in ("tree", primary or "wide"):
        _recipe(tmp_path / system / "zh", "direct")
    calls = []

    def features(work, *args):
        calls.append(work)
        for name in ("feats.scp", "cmvn.scp"):
            (work / "data/listen" / name).touch()

    def blend(main, other, split, cache):
        assert cache == tmp_path.parent / "asr/kaldi_charlm"
        assert calls == [main]
        for name in ("feats.scp", "cmvn.scp"):
            assert (main / "data/listen" / name).samefile(other / "data/listen" / name)
        for folder, kind in ((main, primary or "wide"), (other, "tree")):
            assert (
                folder / "exp/sat/final.mdl"
            ).resolve() == tmp_path / kind / "zh/exp/sat/final.mdl"
            assert not (folder / "data/listen/text").exists()
        return {demo._UTT: ["早", "上", "好"]}

    monkeypatch.setattr(demo.kaldi_recipe, "features", features)
    monkeypatch.setattr(demo.kaldi_decode, "decode", lambda *a, **kw: None)
    monkeypatch.setattr(demo.kaldi_charlm, "blend", blend)
    wav = _wav(tmp_path / "current.wav")
    assert demo.transcribe("zh", wav, base=tmp_path, lm="blend", system=primary) == "早上好"
    assert not calls[0].exists()


def test_english_single_path_does_not_require_voxforge(tmp_path, monkeypatch):
    source = tmp_path / "variants/en/wide/expand"
    _recipe(source, "direct")
    lm = source / "data/lang_fourgram"
    lm.mkdir()
    (lm / "words.txt").write_text("<eps> 0\nhello 1\n")
    monkeypatch.setattr(demo.kaldi_recipe, "features", lambda *a: None)
    monkeypatch.setattr(demo.kaldi_decode, "decode", lambda *a, **kw: None)
    monkeypatch.setattr(demo.kaldi_full, "rescore", lambda *a, **kw: None)

    def read(self, sources):
        assert self.split == "listen"
        assert sources == {demo.kaldi_fusion.Source(self.root, "fourgram", 15): 1}
        return {demo._UTT: ["hello"]}

    monkeypatch.setattr(demo.kaldi_fusion._Session, "blend", read)
    wav = _wav(tmp_path / "new.wav")
    assert demo.transcribe("en", wav, base=tmp_path, lm="single") == "hello"


def test_compact_english_uses_the_packaged_rescorer(tmp_path, monkeypatch):
    source = tmp_path / "variants/en/deep/expand"
    _recipe(source, "direct")
    (source / "data/lang_fourgram").mkdir()
    monkeypatch.setattr(demo.kaldi_recipe, "features", lambda *a: None)
    monkeypatch.setattr(demo.kaldi_decode, "decode", lambda *a, **kw: None)

    def gated(work, split):
        assert split == "listen"
        assert (work / "data/lang_fourgram").resolve() == source / "data/lang_fourgram"
        return {demo._UTT: ["small"]}

    monkeypatch.setattr(demo.kaldi_full, "gated", gated)
    wav = _wav(tmp_path / "clip.wav")
    assert demo.transcribe("en", wav, base=tmp_path, lm="compact") == "small"
