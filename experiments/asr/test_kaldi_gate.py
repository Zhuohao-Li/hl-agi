from types import SimpleNamespace

import pytest

from experiments.asr import kaldi_gate as gate


@pytest.mark.parametrize(
    "text",
    ["", "speaker [1 0", "s [1 0] s [1 0]", "s [1 inf]", "s [1 0 0]", "s []"],
)
def test_reject_missing_or_invalid_transform(text):
    with pytest.raises(ValueError):
        gate._adapted(text)


def test_affine_offset_counts_as_adaptation():
    assert gate._adapted("s [1 0 0\n0 1 0]\nt [1 0 0\n0 1 -.00001]") == {"s": False, "t": True}


def test_mixed_speakers_with_no_reference(tmp_path, monkeypatch):
    data = tmp_path / "data/demo"
    data.mkdir(parents=True)
    (data / "utt2spk").write_text("x a\ny b\nz b\n")
    folder = tmp_path / "exp/sat/decode_direct_demo"
    folder.mkdir(parents=True)
    (folder / "num_jobs").write_text("2")

    def matrices(root, command, *files, **kwargs):
        assert files == (folder / "trans.1", folder / "trans.2")
        return SimpleNamespace(stdout=b"b [0.5 0]\na [1 0]\n")

    flags = []

    def blend(self, sources):
        (src,) = sources
        flags.append(src.first_pass)
        return {k: ["甲" if src.first_pass else "乙"] for k in "xyz"}

    monkeypatch.setattr(gate.kaldi_fusion, "_run", matrices)
    monkeypatch.setattr(gate.kaldi_fusion._Session, "blend", blend)
    assert gate.predict(tmp_path, "demo") == {"x": ["甲"], "y": ["乙"], "z": ["乙"]}
    assert sorted(flags) == [False, True]
    (data / "utt2spk").write_text("x c\n")
    with pytest.raises(ValueError, match="speakers"):
        gate.predict(tmp_path, "demo")
