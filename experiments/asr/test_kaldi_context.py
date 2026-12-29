"""Synthetic N-best archives, without Kaldi, audio or any reference files."""

import gzip
import subprocess

import pytest

from experiments.asr import kaldi_context as context


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    monkeypatch.setattr(context.mandarin_text, "sentences", lambda: ["南有云山", "山河秀美"])
    (tmp_path / "path.sh").write_text(
        """
lattice-to-nbest() {
    [[ "$2" == --n=50 ]] || return 1
    cat
}
nbest-to-linear() {
    while read -r key lm ac ids; do
        echo "$key $ids" >> "${3#ark,t:}"
        echo "$key $lm" >> "${4#ark,t:}"
        echo "$key $ac" >> "${5#ark,t:}"
    done
}
"""
    )
    for graph, lexicon, lines in (
        (
            "words",
            "过 1\n客 2\n云山 3\n<unk> 4\n",
            ["talk-a-1 1 15 1 2\n", "talk-b-1 100 0 3 4\n"],
        ),
        (
            "dense",
            "云 1\n山 2\n花 3\n",
            ["talk-a-1 1000 0 3\ntalk-a-2 1000 3 1 2\n", "talk-b-1 0 0 1 2\n"],
        ),
    ):
        table = tmp_path / "data" / f"lang_{graph}"
        table.mkdir(parents=True)
        (table / "words.txt").write_text(lexicon, encoding="utf-8")
        out = tmp_path / "exp/sat" / f"decode_{graph}_dev"
        out.mkdir(parents=True)
        (out / "num_jobs").write_text("2\n")
        for i, row in enumerate([*lines, "stale-1 0 0 1\n"], 1):
            (out / f"lat.{i}.gz").write_bytes(gzip.compress(row.encode()))
    return tmp_path


def test_rerank_two_shards_separate_offsets_and_preserve_ties(recipe):
    # The second dense path pays 3 / 12 but gains two covered positions.
    # On utterance b both graphs tie, so keep the word path including <unk>.
    assert context.predict(recipe, "dev") == {
        "talk-a": ["云", "山"],
        "talk-b": ["云", "山", "<unk>"],
    }


def test_direct_uses_its_own_graph_word_ids(recipe):
    graph = recipe / "exp/sat/graph_direct"
    graph.mkdir()
    (graph / "words.txt").write_text("河 1\n山 2\n")
    out = graph.parent / "decode_direct_dev"
    out.mkdir()
    (out / "num_jobs").write_text("1\n")
    (out / "lat.1.gz").write_bytes(gzip.compress(b"talk-a-1 1 12 2 1\n"))
    assert list(context._paths(recipe, "dev", "direct", "0.083333", 12)) == [
        ("talk-a", 0.0, "山河", ["山", "河"])
    ]


def test_seen_is_sentence_local_and_overlap_counts_once(recipe):
    seen = context._seen({"有云山河", "山山", "山河秀美"})
    assert "山山" not in seen
    assert "云山河" not in seen
    assert context._support("有云山河", seen) == 2 + 2 + 2 + 1
    assert context._support("云\0山", seen) == 0
    assert context._support("山河秀美", seen) == 12


def test_reject_missing_shard_and_bad_split(recipe):
    with pytest.raises(ValueError):
        context.predict(recipe, "../../other")
    (recipe / "exp/sat/decode_words_dev/num_jobs").write_text("4")
    with pytest.raises(subprocess.CalledProcessError):
        context.predict(recipe, "dev")


@pytest.mark.parametrize("bad", ["a 3\na 4\n", "a nan\n", "a inf\n"])
def test_validate_path_costs(tmp_path, bad):
    path = tmp_path / "costs"
    path.write_text(bad)
    with pytest.raises(ValueError):
        context._costs(path)
