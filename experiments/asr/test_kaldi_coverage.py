import pytest

from experiments.asr import kaldi_coverage


def test_reference_oov_gets_nonmatching_id(tmp_path):
    words = tmp_path / "words.txt"
    words.write_text("<eps> 0\nhello 1\n<unk> 2\n")
    (tmp_path / "text").write_text("a HELLO outside\n")
    assert kaldi_coverage._references(tmp_path, words) == "a 1 3\n"
    with pytest.raises(ValueError, match="development graphs"):
        kaldi_coverage.diagnostic(tmp_path, "holdout_spk")
