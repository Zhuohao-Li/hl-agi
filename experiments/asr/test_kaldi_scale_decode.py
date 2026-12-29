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
