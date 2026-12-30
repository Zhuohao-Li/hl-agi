from pathlib import Path

import pytest

from experiments.asr import kaldi_scale_decode as runner


def fixture(root):
    folder = root / "data/validation"
    folder.mkdir(parents=True)
    for item in ("wav.scp", "utt2spk", "feats.scp"):
        (folder / item).write_text("one foo\ntwo bar\n")
    for item in ("spk2utt", "cmvn.scp"):
        (folder / item).write_text("speaker v\n")
    (folder / "text").write_text("one secret\ntwo withheld\n")
    return folder


def test_inputs_private_splits(tmp_path):
    source = fixture(tmp_path)
    target = tmp_path / "new/data/validation"
    runner.inputs(source, target)
    assert (target / "feats.scp").resolve() == source / "feats.scp"
    assert not (target / "text").exists()
    (source / "feats.scp").write_text("one foo\n")
    with pytest.raises(ValueError, match="mismatch"):
        runner.inputs(source, target)


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_eval_does_not_fit_or_receive_transcripts(lang, tmp_path, monkeypatch):
    root = tmp_path / "scale" / lang
    seed = tmp_path / lang
    fixture(seed)
    (root / "exp/sat").mkdir(parents=True)
    (root / "train.sha256").write_text("abc")
    (root / "exp/sat/.complete").write_text("stale")
    with pytest.raises(ValueError, match="manifest"):
        runner.decode(tmp_path, "scale", lang, "validation", 3)
    (root / "exp/sat/.complete").write_text("abc")
    for item in ("vox", "adapt"):
        for sub in (f"graph_{item}", f"decode_{item}_validation"):
            (seed / "exp/vox" / sub).mkdir(parents=True)
    calls = []

    def decode(base, model, graph, split, *, sat, nj):
        assert sat and nj == 1 and model == "sat"
        assert base == root and not (root / "data" / split / "text").exists()
        calls.append(graph)

    monkeypatch.setattr(runner.kaldi_decode, "decode", decode)
    monkeypatch.setattr(runner.kaldi_rescore, "rescore", lambda *args, lm: calls.append(lm))
    monkeypatch.setattr(runner.kaldi_large, "rescore", lambda *args: calls.append("large"))
    runner.decode(tmp_path, "scale", lang, "validation", 3)
    assert calls == (["direct", "large"] if lang == "en" else ["direct", "lm3", "words", "dense"])


def test_training_data_cannot_be_a_decode_split():
    with pytest.raises(ValueError, match="evaluation"):
        runner.decode(Path("."), "scale", "en", "train", 1)


def test_mmi_isolated_workspace(tmp_path, monkeypatch):
    source, root = (tmp_path / system / "en" for system in ("scale", "mmi"))
    sat = source / "exp/sat"
    sat.mkdir(parents=True)
    (source / "exp/mmi").mkdir()
    (source / "train.sha256").write_text("new")
    for file in (
        "tree",
        "phones.txt",
        "final.mat",
        "final.mdl",
        "final.alimdl",
        "splice_opts",
        "cmvn_opts",
        ".complete",
    ):
        (sat / file).write_text("new")
    (sat / "graph_direct").mkdir()
    (source / "exp/mmi/.complete").write_text("old")
    (source / "exp/mmi/final.mdl").write_text("boosted")
    monkeypatch.setattr(runner.kaldi_refresh, "workspace", lambda *args: root)
    with pytest.raises(ValueError, match="training manifests"):
        runner.mmi_workspace(tmp_path, "en")
    (source / "exp/mmi/.complete").write_text("new")
    for _ in range(2):
        assert runner.mmi_workspace(tmp_path, "en") == root
    assert (root / "exp/sat/graph_direct").resolve() == sat / "graph_direct"
    assert (root / "exp/mmi/final.mdl").read_text() == "boosted"
    assert (root / "exp/sat/final.mdl").read_text() == "new"
    assert (root / "exp/sat/phones.txt").resolve() == sat / "phones.txt"
    assert not (root / "exp/sat").is_symlink()


@pytest.mark.parametrize("graphs", ["direct", "words"])
def test_only_requested_mandarin_graphs_run(tmp_path, monkeypatch, graphs):
    fixture(tmp_path / "zh")
    calls = []

    def decode(root, model, graph, split, **kw):
        calls.append(graph)

    monkeypatch.setattr(runner.kaldi_decode, "decode", decode)
    monkeypatch.setattr(
        runner.kaldi_rescore, "rescore", lambda *a, **kw: pytest.fail("Unexpected dense rescoring")
    )
    runner.decode(tmp_path, "seed", "zh", "validation", 2, graphs=graphs)
    assert calls == (["direct"] if graphs == "direct" else ["direct", "words"])
    with pytest.raises(ValueError, match="Mandarin"):
        runner.decode(tmp_path, "seed", "en", "validation", 2, graphs=graphs)


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_shared_preparation_never_runs_the_sat_baseline(tmp_path, monkeypatch, lang):
    source = fixture(tmp_path / lang)
    (source / "cmvn.scp").unlink()
    calls = []

    def make_features(*args):
        calls.append("features")
        (source / "cmvn.scp").write_text("speaker x\n")

    monkeypatch.setattr(runner.kaldi_recipe, "features", make_features)
    monkeypatch.setattr(runner.kaldi_vox, "decode", lambda *a, **k: calls.append("vox"))
    monkeypatch.setattr(runner.kaldi_vox_adapt, "decode", lambda *a, **k: calls.append("adapt"))
    runner.decode(tmp_path, "seed", lang, "validation", 3, shared_only=True)
    assert calls == (["features", "vox", "adapt"] if lang == "en" else ["features"])
    with pytest.raises(ValueError, match="seed workspace"):
        runner.decode(tmp_path, "scale", lang, "validation", 3, shared_only=True)
