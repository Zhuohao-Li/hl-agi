import sys

import pytest

from experiments.asr import kaldi_score


@pytest.fixture
def files(tmp_path):
    data = tmp_path / "data" / "dev"
    data.mkdir(parents=True)
    words = tmp_path / "words.txt"
    hyp = tmp_path / "hyp.txt"
    (data / "text").write_text("u2 don't stop now\nu1 你 好\nu3 hello\n", encoding="utf-8")
    (data / "id_map.tsv").write_text("u3\t003\nu1\t原句\nu2\t002\n", encoding="utf-8")
    words.write_text(
        "<eps> 0\nDON'T 1\nSTOP 2\nnow 3\n你 4\n好 5\nhello 6\n<UNK> 7\n#0 8\n<s> 9\n</s> 10\n",
        encoding="utf-8",
    )
    hyp.write_text("u1 [ 4 5 ]\nu2 9 1 0 2 7 8 10\n", encoding="utf-8")
    return data, words, hyp


def test_output_order_case_unknown_symbol_and_missing_hypothesis(files):
    assert kaldi_score.read(*files) == [
        ("002", 3, 3, 1),
        ("原句", 2, 2, 0),
        ("003", 1, 0, 1),
    ]


def test_empty_and_repeated_tokens(files):
    _, _, hyp = files
    hyp.write_text("u2\nu3 6 6 6\nu1 [ ]\n", encoding="utf-8")
    assert kaldi_score.read(*files) == [
        ("002", 3, 0, 3),
        ("原句", 2, 0, 2),
        ("003", 1, 3, 2),
    ]
    hyp.write_text("", encoding="utf-8")
    assert sum(r[-1] for r in kaldi_score.read(*files)) == 6


@pytest.mark.parametrize(
    ("record", "error"),
    [
        ("u2 500\n", "unknown word ID"),
        ("u2 invalid\n", "unknown word ID"),
        ("u2 1\nu2 2\n", "duplicate key"),
        ("unrelated 1\n", "Unexpected hypothesis"),
    ],
)
def test_reject_bad_hypotheses(files, record, error):
    files[2].write_text(record, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        kaldi_score.read(*files)


def test_reject_nonunique_word_ids(files):
    _, words, _ = files
    words.write_text("a 1\nb 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate word ID"):
        kaldi_score.read(*files)


def test_reject_incomplete_mapping(files):
    data, _, _ = files
    (data / "id_map.tsv").write_text("u1\t001\n", encoding="utf-8")
    with pytest.raises(ValueError, match="id_map"):
        kaldi_score.read(*files)


def test_cli_reports_token_weighted_error_rate(files, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["kaldi_score", *map(str, files)])
    kaldi_score.main()
    output = capsys.readouterr()
    assert output.out.splitlines() == [
        "id,reference,recognized,edits",
        "002,3,3,1",
        "原句,2,2,0",
        "003,1,0,1",
    ]
    assert "utterances=3, empty=1" in output.err
    assert "2/6 = 33.33%" in output.err


def test_character_counts_include_unknowns_and_missing_utterances(files):
    data, words, hyp = files
    (data / "text").write_text("u2 你好 <unk>\nu1 你 好\nu3 上海\n", encoding="utf-8")
    words.write_text("你 1\n好 2\n你好 3\n<UNK> 4\n[noise] 5\n", encoding="utf-8")
    hyp.write_text("u2 1 2 4 5\nu1 3\n", encoding="utf-8")
    assert kaldi_score.read(*files, characters=True) == [
        ("002", 3, 4, 1),
        ("原句", 2, 2, 0),
        ("003", 2, 0, 2),
    ]
    assert kaldi_score.read(*files)[1] == ("原句", 2, 1, 2)


def test_character_cli(files, monkeypatch, capsys):
    data, words, hyp = files
    (data / "text").write_text("u1 上海\n", encoding="utf-8")
    (data / "id_map.tsv").write_text("u1\t原句\n", encoding="utf-8")
    words.write_text("上山 1\n", encoding="utf-8")
    hyp.write_text("u1 1\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["kaldi_score", *map(str, files), "--characters"])
    kaldi_score.main()
    output = capsys.readouterr()
    assert output.out.splitlines()[-1] == "原句,2,2,1"
    assert "1/2 = 50.00%" in output.err


def test_cross_graph_tokens_do_not_need_transcripts(files):
    data, words, hyp = files
    (data / "text").unlink()
    words.write_text("<eps> 0\n你好 1\n<unk> 2\n", encoding="utf-8")
    hyp.write_text("u1 1 0 2\nu2 [ ]\n")
    assert kaldi_score.transcripts(words, hyp, characters=True) == {
        "u1": ["你", "好", "<unk>"],
        "u2": [],
    }
    assert kaldi_score.transcripts(words, hyp) == {"u1": ["你好", "<unk>"], "u2": []}
