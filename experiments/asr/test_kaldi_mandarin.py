import pytest

from experiments.asr import kaldi_mandarin as zh


def test_private_decode_keeps_reference_out_and_caps_jobs(tmp_path, monkeypatch):
    data = tmp_path / "zh/data/confirm"
    data.mkdir(parents=True)
    root = tmp_path / "scale/zh"
    (root / "exp/sat").mkdir(parents=True)
    for stamp in ("train.sha256", "exp/sat/.complete"):
        (root / stamp).write_text("same")
    for name in ("wav.scp", "feats.scp", "cmvn.scp", "spk2utt", "utt2spk", "text"):
        (data / name).write_text("u u\n")
    calls = []
    monkeypatch.setattr(zh.kaldi_decode, "decode", lambda *a, **kw: calls.append((a, kw)))
    split = zh.decode(root, data, "confirm", 5)
    assert split == "short_confirm"
    assert not (root / "data" / split / "text").exists()
    assert calls == [((root, "sat", "direct", split), {"sat": True, "nj": 1, "min_count": 400})]
    (root / "train.sha256").write_text("changed")
    with pytest.raises(ValueError, match="manifest"):
        zh.decode(root, data, "confirm", 5)


@pytest.mark.parametrize("split", ["blind", "check", "holdout", "official"])
def test_no_threshold_sweep_on_held_out_audio(tmp_path, split):
    with pytest.raises(ValueError, match="development"):
        zh.compare(tmp_path, "scale", split, 1)
