import hashlib

import pytest

from experiments.asr import kaldi_clean_compare as report


def test_paired_dev_counts_cannot_hide_misalignment(tmp_path, monkeypatch, capsys):
    digest = hashlib.sha256(b"1-2-3\n1-2-4\n2-3-4\n").hexdigest()
    monkeypatch.setitem(report.kaldi_clean_dev.SPLITS, "mini", (3, 10, digest))
    a, b = tmp_path / "a", tmp_path / "b"
    header = "split,id,reference,recognized,errors\n"
    text = "mini,1-2-3,8,8,4\nmini,1-2-4,1,0,1\nmini,2-3-4,1,1,0\n"
    a.write_text(header + text)
    b.write_text(header + text.replace(",8,8,4", ",8,8,3"))
    inputs = [("seed", a), ("trial", b)]
    cols, rows = report.compare("mini", inputs)
    assert cols == ("id", "reference", "seed", "trial")
    assert rows[0] == ("1-2-3", 8, 4, 3)
    report.summarize(cols, rows)
    result = capsys.readouterr().out
    assert "trial 4/10 WER 40.0000%" in result and "2 readers" in result
    assert "utterance mean 45.8333%, exact 1/3" in result
    with pytest.raises(ValueError, match="label"):
        report.compare("mini", [("seed", a), ("seed", b)])
    for bad in (
        text.replace("2-3-4", "1-2-4"),
        text.replace("2-3-4", "2-3-5"),
        text.replace(",8,8,4", ",7,8,4").replace(",1,1,0", ",2,1,1"),
        text.replace(",1,0,1", ",1,0,0"),
    ):
        b.write_text(header + bad)
        with pytest.raises(ValueError):
            report.compare("mini", inputs)
    per_wav = "split,id,reference,recognized,errors,features\n" + text.replace("\n", ",per-wav\n")
    b.write_text(per_wav)
    with pytest.raises(ValueError, match="feature protocols"):
        report.compare("mini", inputs)
    a.write_text(per_wav)
    assert report.compare("mini", inputs)[1][0] == ("1-2-3", 8, 4, 4)
    for value in ("batch", "", "other"):
        b.write_text(per_wav.replace("per-wav", value, 1))
        with pytest.raises(ValueError, match="feature protocol"):
            report.compare("mini", inputs)
