"""Synthetic acoustic indices only. All Kaldi commands are mocked."""

from hashlib import sha256

import pytest

from experiments.asr import kaldi_control as control


def _fixture(base, lang, monkeypatch):
    source = base / lang
    official = source / "data/official"
    official.mkdir(parents=True)
    other = "en" if lang == "zh" else "zh"
    monkeypatch.setattr(
        control.kaldi_blind, "_manifest", lambda: [(other, 0), (lang, 2), (lang, 5)]
    )
    utts = {}
    for i in (1, 2, 3, 5):
        spk = f"official-{lang}-{i:04d}"
        utts[f"{spk}-{i:06d}"] = spk
    for name, keys in (("feats.scp", utts), ("cmvn.scp", utts.values())):
        (official / name).write_text(
            "".join(f"{k} /audio.ark:{j + 1}\n" for j, k in enumerate(keys))
        )
    (official / "utt2spk").write_text("".join(f"{u} {s}\n" for u, s in utts.items()))
    (official / "spk2utt").write_text("".join(f"{s} {u}\n" for u, s in utts.items()))
    sat = source / "exp/sat"
    sat.mkdir(parents=True)
    for name in ("tree", "final.mat", "final.mdl", "final.alimdl", "splice_opts", "cmvn_opts"):
        (sat / name).touch()
    for name in ("graph_direct", "graph_words", "graph_lm3"):
        (sat / name).mkdir()
    for name in (
        "steps",
        "utils",
        "data/lang_dense",
        "data/lang_lm3",
        "data/lang_books",
        "data/lang_large",
    ):
        (source / name).mkdir()
    (source / "path.sh").touch()
    if lang == "en":
        (base / "voxforge").mkdir()
        (base / "voxforge/model").write_bytes(b"pinned")
        monkeypatch.setattr(control.kaldi_vox, "FILES", {"model": sha256(b"pinned").hexdigest()})
    return list(utts)[1::2]


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_private_decoder_uses_official_offsets_and_returns_blind_keys(tmp_path, monkeypatch, lang):
    first, second = _fixture(tmp_path, lang, monkeypatch)
    streams = {first: ["a"], second: []}
    calls = []
    roots = []

    def decode(work, model, graph, split, *, sat, nj):
        roots.append(work)
        assert work != tmp_path / lang and (model, split, sat, nj) == ("sat", "control", True, 2)
        data = work / "data/control"
        assert {p.name for p in data.iterdir()} == {"utt2spk", "spk2utt", "feats.scp", "cmvn.scp"}
        assert (data / "feats.scp").read_text() == f"{first} /audio.ark:2\n{second} /audio.ark:4\n"
        assert (data / "cmvn.scp").read_text() == (
            f"official-{lang}-0002 /audio.ark:2\nofficial-{lang}-0005 /audio.ark:4\n"
        )
        assert (work / "exp/sat" / f"graph_{graph}").is_symlink()
        calls.append(graph)

    monkeypatch.setattr(control.kaldi_decode, "decode", decode)
    monkeypatch.setattr(control.kaldi_rescore, "rescore", lambda *a, **kw: calls.append(kw["lm"]))
    monkeypatch.setattr(control.kaldi_large, "rescore", lambda *a: calls.append("large"))
    monkeypatch.setattr(control.kaldi_vox, "decode", lambda *a, **kw: calls.append("vox"))
    monkeypatch.setattr(control.kaldi_paired, "original", lambda *a: streams)
    monkeypatch.setattr(control.kaldi_compare, "predict", lambda *a: streams)
    expected = {f"blind-{lang}-000-000000": ["a"], f"blind-{lang}-001-000001": []}
    assert control.original(tmp_path, lang, 8) == expected
    assert calls == (
        ["direct", "large", "vox"] if lang == "en" else ["direct", "lm3", "words", "dense"]
    )
    assert not roots[0].exists()
    assert not (tmp_path / lang / "data/control").exists()


@pytest.mark.parametrize("file", ["utt2spk", "spk2utt", "feats.scp", "cmvn.scp"])
def test_incomplete_input_fails_before_decode(tmp_path, monkeypatch, file):
    _fixture(tmp_path, "zh", monkeypatch)
    (tmp_path / "zh/data/official" / file).write_text("")
    monkeypatch.setattr(control.kaldi_decode, "decode", lambda *a, **kw: pytest.fail("decoded"))
    with pytest.raises(ValueError, match="isolated|Incomplete"):
        control.original(tmp_path, "zh")


def test_missing_word_graph_utterance_rejected_before_vote(monkeypatch, tmp_path):
    monkeypatch.setattr(control.kaldi_rescore, "rescore", lambda *a, **kw: None)
    monkeypatch.setattr(
        control.kaldi_compare, "predict", lambda *a: {} if a[3] == "words" else {"utt": []}
    )
    with pytest.raises(ValueError, match="Incomplete Mandarin"):
        control._predict(tmp_path, "zh", {"utt"}, 1)
