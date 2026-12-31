"""Exercise compact offline speaker adaptation without Kaldi or real audio."""

import sys
from zipfile import ZipFile

import pytest

from experiments.asr import kaldi_listen, small_run
from experiments.asr.test_kaldi_listen import _recipe, _wav


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_one_explicit_speaker_per_batch(tmp_path, monkeypatch, capfd, lang):
    app = tmp_path / "model.pyz"
    with ZipFile(app, "w"):
        pass
    workspace = tmp_path / "prepared"
    for model in small_run.LANGUAGES[lang]:
        root = workspace / "kaldi" / small_run.ROOTS[model]
        _recipe(root, "direct")
        if lang == "en":
            (root / "data/lang_fourgram").mkdir()
    (workspace / ".ready").write_text(f"{small_run._key(app)} {lang}\n")
    wavs = [_wav(tmp_path / name) for name in ("z |.wav", "a b.wav")]
    keys = ["speaker-000001", "speaker-000002"]
    computed = []
    decoded = []

    def features(root, language, split, nj):
        assert (language, split, nj) == (lang, "listen", 1)
        computed.append(root)
        for name in ("feats.scp", "cmvn.scp"):
            (root / "data/listen" / name).touch()

    def decode(root, model, graph, split, *, sat):
        assert (model, graph, split, sat) == ("sat", "direct", "listen", True)
        data = root / "data/listen"
        assert not (data / "text").exists()
        assert (data / "spk2utt").read_text().split() == ["speaker", *keys]
        assert (data / "utt2spk").read_text().splitlines() == [f"{k} speaker" for k in keys]
        scp = (data / "wav.scp").read_text().splitlines()
        assert [row.split()[0] for row in scp] == keys
        assert [(root / row.split()[1]).resolve() for row in scp] == wavs
        for name in ("feats.scp", "cmvn.scp"):
            assert (data / name).samefile(computed[0] / "data/listen" / name)
        decoded.append(root)

    def predict(*args):
        return {keys[1]: [], keys[0]: ["one", "two"] if lang == "en" else ["语", "音"]}

    monkeypatch.setattr(kaldi_listen.kaldi_recipe, "features", features)
    monkeypatch.setattr(kaldi_listen.kaldi_decode, "decode", decode)
    monkeypatch.setattr(kaldi_listen.kaldi_charlm, "predict", predict)
    monkeypatch.setattr(kaldi_listen.kaldi_full, "gated", predict)
    argv = [app, "listen", lang, *wavs, "--work", workspace, "--same-speaker"]
    monkeypatch.setattr(sys, "argv", list(map(str, argv)))
    small_run.main()
    assert capfd.readouterr().out == ("one two\n\n" if lang == "en" else "语音\n\n")
    assert computed == decoded[:1]
    assert len(decoded) == 1
    assert all(not root.exists() for root in decoded)


@pytest.mark.parametrize("lang", ["en", "zh"])
@pytest.mark.parametrize("prepared", [True, False])
def test_history_only_returns_the_new_utterance(tmp_path, monkeypatch, capfd, lang, prepared):
    app = tmp_path / "compact.pyz"
    with ZipFile(app, "w"):
        pass
    work = tmp_path / "ready"
    clips = [_wav(tmp_path / name) for name in ("first.wav", "past | 2.wav", "new.wav")]

    def prepare(app, dest, langs, *_):
        assert langs == [lang]
        dest.mkdir()
        (dest / ".ready").write_text(f"{small_run._key(app)} {lang}\n")

    def batch(language, wavs, *, lm, **_):
        assert language == lang
        assert list(wavs) == clips
        assert lm == ("compact" if lang == "en" else "charlm")
        return ["earlier", "recent", "current"]

    def isolated(language, wav, *, lm, **_):
        assert language == lang and wav == clips[-1]
        assert lm == ("compact" if lang == "en" else "blend")
        return "alone"

    monkeypatch.setattr(small_run, "prepare", prepare)
    monkeypatch.setattr(kaldi_listen, "transcribe_batch", batch)
    monkeypatch.setattr(kaldi_listen, "transcribe", isolated)
    args = [app, "listen", lang, clips[-1]]
    if prepared:
        prepare(app, work, [lang])
        args.extend(["--work", work])
    monkeypatch.setattr(sys, "argv", list(map(str, [*args, "--history", *clips[:-1]])))
    small_run.main()
    assert capfd.readouterr().out == "current\n"
    monkeypatch.setattr(sys, "argv", list(map(str, args)))
    small_run.main()
    assert capfd.readouterr().out == "alone\n"


@pytest.mark.parametrize(
    "args",
    [
        ["a.wav", "b.wav", "--history", "past.wav"],
        ["a.wav", "--same-speaker", "--history", "past.wav"],
        ["a.wav", "--history"],
    ],
)
def test_bad_history_never_prepares_a_graph(tmp_path, monkeypatch, args):
    app = tmp_path / "compact.pyz"
    with ZipFile(app, "w"):
        pass
    monkeypatch.setattr(sys, "argv", [str(app), "listen", "en", *args])
    monkeypatch.setattr(small_run, "prepare", lambda *_: pytest.fail("unexpected graph build"))
    monkeypatch.setattr(kaldi_listen, "_validate", lambda *_: pytest.fail("unexpected WAV"))
    with pytest.raises(SystemExit) as exc:
        small_run.main()
    assert exc.value.code == 2


def test_batch_validates_all_inputs_and_outputs(tmp_path, monkeypatch):
    first = _wav(tmp_path / "one.wav")
    second = _wav(tmp_path / "two.wav")
    invalid = _wav(tmp_path / "bad.wav", rate=8000)
    with pytest.raises(ValueError, match="PCM16"):
        kaldi_listen.transcribe_batch("en", [first, invalid], lm="compact")
    with pytest.raises(ValueError, match="same-speaker"):
        kaldi_listen.transcribe_batch("en", [], lm="compact")
    with pytest.raises(ValueError, match="same-speaker"):
        kaldi_listen.transcribe_batch("en", [first, second], lm="direct")
    monkeypatch.setattr(kaldi_listen, "_ensemble", lambda *a, **kw: {kaldi_listen._UTT: []})
    with pytest.raises(ValueError, match="each recording"):
        kaldi_listen.transcribe_batch("en", [first, second], lm="compact")


def test_basis_is_for_isolated_audio_only(tmp_path, monkeypatch):
    root = tmp_path / small_run.ROOTS["en"]
    _recipe(root, "direct")
    (root / "data/lang_fourgram").mkdir()
    (root / "exp/sat/graph_direct/basis.mat").touch()
    options = []
    monkeypatch.setattr(kaldi_listen.kaldi_recipe, "features", lambda *args: None)
    monkeypatch.setattr(kaldi_listen.kaldi_decode, "decode", lambda *args, **kw: options.append(kw))
    monkeypatch.setattr(
        kaldi_listen.kaldi_full,
        "gated",
        lambda root, split: {
            r.split()[0]: [] for r in (root / "data/listen/utt2spk").read_text().splitlines()
        },
    )
    a, b = _wav(tmp_path / "a.wav"), _wav(tmp_path / "b.wav")
    for wavs in ([a], [a, b]):
        kaldi_listen.transcribe_batch("en", wavs, base=tmp_path, lm="compact")
    assert options == [{"sat": True, "basis": True}, {"sat": True}]
