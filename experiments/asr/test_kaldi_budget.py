"""Small mock recipes. No trained models or Kaldi installation needed."""

import sys

import pytest

from experiments.asr import kaldi_budget as budget


def put(path, size=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def recipe(root, *graphs):
    sat = root / "exp/sat"
    for name in budget.kaldi_size.SAT_FILES:
        put(sat / name)
    for graph in graphs:
        folder = sat / f"graph_{graph}"
        for name in budget.GRAPH:
            put(folder / name)
        put(folder / "phones/align_lexicon.int", 3)
        put(folder / "training.log", 10_000)
    put(sat / "decode_direct_x/lat.1.gz", 10_000)
    put(root / "data/local/dict/lexicon.txt", 10_000)
    put(root / "conf/mfcc.conf", 4)
    put(root / "conf/pitch.conf", 6)


def test_charlm_reuses_one_graph_and_replaces_the_old_lm(tmp_path, monkeypatch):
    recipe(tmp_path, "direct")
    monkeypatch.setattr(budget.kaldi_charlm, "DIRECTORY", tmp_path / "lm")
    put(tmp_path / "data/lang_dense/words.txt")
    put(tmp_path / "data/lang_dense/G.fst", 3)
    for filename in ("G.carpa", "manifest.json", "old.fst"):
        put(tmp_path / "lm" / filename, 4)
    assert budget.payload(tmp_path, "charlm") == {
        "acoustic": 6,
        "direct": 7,
        "dense": 4,
        "charlm": 12,
    }
    companion = tmp_path / "tree"
    recipe(companion, "direct")
    (companion / "data/lang_dense").symlink_to(tmp_path / "data/lang_dense")
    counts = budget.payload(tmp_path, "charlm", companion=companion)
    assert counts["companion"] == 13
    with pytest.raises(ValueError, match="two different"):
        budget.payload(tmp_path, "charlm", companion=tmp_path)


def test_gate_and_news_share_two_pass_graph(tmp_path):
    recipe(tmp_path, "direct", "words")
    put(tmp_path / "data/lang_words/G.fst", 10_000)
    put(tmp_path / "data/lang_words/words.txt", 5)
    index = put(tmp_path / "joint.npz", 11)
    gate = budget.payload(tmp_path, "gate")
    assert gate == {"acoustic": 6, "direct": 7}
    assert budget.payload(tmp_path, "news", news_index=index) == {**gate, "words": 7, "news": 16}
    assert budget.payload(tmp_path, "gate", runtime_only=True) == {
        "acoustic": 6,
        "features": 10,
        "direct": 4,
    }
    index.unlink()
    with pytest.raises(FileNotFoundError, match="joint.npz"):
        budget.payload(tmp_path, "news", news_index=index)


@pytest.mark.parametrize("variant", ("scale/en", "variants/en/scale/expand"))
@pytest.mark.parametrize("lm", ("full", "fourgram"))
def test_only_selected_lm_and_one_vox_package(tmp_path, variant, lm):
    root = tmp_path / variant
    recipe(root, "direct")
    put(root / "data/lang_books/G.fst", 2)
    put(root / "data/lang_books/words.txt")
    for name, size in (("full", 7), ("fourgram", 9)):
        put(root / f"data/lang_{name}/words.txt")
        put(root / f"data/lang_{name}/G.carpa", size)
    main = {"acoustic": 6, "direct": 7, "books": 3, lm: 8 if lm == "full" else 10}
    assert budget.payload(root, lm, vox=False) == main
    with pytest.raises(FileNotFoundError, match="voxforge"):
        budget.payload(root, lm)
    for name in budget.kaldi_size.FILES:
        put(tmp_path / "voxforge" / name, 2)
    put(root / "exp/vox/graph_adapt/words.txt", 10_000)
    assert budget.payload(root, lm) == {**main, "vox": 8}
    (root / f"data/lang_{lm}/G.carpa").unlink()
    with pytest.raises(FileNotFoundError, match="G.carpa"):
        budget.payload(root, lm)


def test_symlinks_and_hard_links_share_one_entity(tmp_path):
    recipe(tmp_path, "direct")
    words = tmp_path / "exp/sat/graph_direct/words.txt"
    for lang, name in (("books", "G.fst"), ("full", "G.carpa")):
        put(tmp_path / f"data/lang_{lang}" / name, 2)
    (tmp_path / "data/lang_books/words.txt").hardlink_to(words)
    (tmp_path / "data/lang_full/words.txt").symlink_to(words)
    assert budget.payload(tmp_path, "full", vox=False) == {
        "acoustic": 6,
        "direct": 7,
        "books": 2,
        "full": 2,
    }


def test_cli_inventory(monkeypatch, capsys, tmp_path):
    recipe(tmp_path, "direct")
    monkeypatch.setattr(sys, "argv", ["kaldi_budget", str(tmp_path), "gate", "--list"])
    budget.main()
    output = capsys.readouterr().out
    assert "13 bytes" in output
    assert output.count("HCLG.fst") == 1
    assert "training.log" not in output
