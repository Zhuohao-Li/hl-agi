"""Synthetic tests for aligning compact lattice posterior distributions."""

import gzip
import shlex
import shutil
from pathlib import Path

import pytest

from experiments.asr.kaldi_consensus import _parse, best, combine, predict, read


def test_parse_deletions_and_equivalent_labels():
    symbols = {0: "", 1: "red", 2: "red", 3: "blue"}
    rows = b"u [ 0 1 ] [ 1 0.2 2 0.4 3 0.4 ] [ 3 0.4 0 0.6 ]\nv [ 0 1 ]\n"
    networks = _parse(rows, symbols)
    assert len(networks["u"]) == 2
    assert networks["u"][0] == pytest.approx({"red": 0.6, "blue": 0.4})
    assert best(networks) == {"u": ["red"], "v": []}


@pytest.mark.parametrize(
    "bad",
    [b"", b"u [ 1 1 ]\nu [ 1 1 ]", b"u [ 1 1", b"u [ 1 .2 ]", b"u [ 2 1 ]", b"u [ 1 nan ]"],
)
def test_malformed_archive(bad):
    with pytest.raises(ValueError):
        _parse(bad, {1: "word"})


def test_word_confidence_can_override_a_top_choice_with_higher_support():
    a = {"u": [{"red": 0.55, "blue": 0.45}]}
    b = {"u": [{"blue": 0.9, "red": 0.1}]}
    assert best(a) == {"u": ["red"]}
    assert best(combine(a, b)) == {"u": ["blue"]}
    with pytest.raises(ValueError, match="utterance"):
        combine(a, {"other": []})


def test_align_insertions_and_favor_left_path_on_ties():
    left = {"a": [{"I": 1}, {"am": 1}, {"here": 1}], "b": []}
    right = {"b": [{"yes": 1}], "a": [{"I": 1}, {"here": 1}]}
    joined = combine(left, right)
    assert joined["a"][1] == {"am": 0.5, "": 0.5}
    assert best(joined) == best(left)
    assert best(combine(right, left)) == best(right)


def test_native_mbr_with_independent_graph_vocabularies(tmp_path):
    tools = Path(__file__).resolve().parents[2] / ".cache/kaldi/env/bin"
    if not (tools / "lattice-mbr-decode").is_file():
        path = shutil.which("lattice-mbr-decode")
        if not path:
            pytest.skip("Kaldi is optional")
        tools = Path(path).parent
    (tmp_path / "path.sh").write_text(f'export PATH={shlex.quote(str(tools))}:"$PATH"\n')

    def graph(model, name, table, words, arcs):
        path = tmp_path / f"exp/{model}/decode_{name}_demo"
        path.mkdir(parents=True)
        symbols = tmp_path / table / "words.txt"
        symbols.parent.mkdir(parents=True)
        symbols.write_text("<eps> 0\n" + words)
        (path / "num_jobs").write_text("1\n")
        (path / "lat.1.gz").write_bytes(gzip.compress(f"u \n{arcs}1 0,0,\n\n".encode()))
        return path, symbols

    primary = graph(
        "sat", "full", "data/lang_full", "red 1\nblue 2\n", "0 1 1 0,0,1\n0 1 2 0,3,2\n"
    )
    graph("sat", "large_direct", "data/lang_large", "green 1\n", "0 1 1 0,0,3\n")
    graph("vox", "vox", "exp/vox/graph_vox", "blue 1\n", "0 1 1 0,0,4\n")
    graph("vox", "adapt", "exp/vox/graph_adapt", "blue 8\n", "0 1 8 0,0,5\n")
    assert best(read(*primary, 12)) == {"u": ["red"]}
    assert predict(tmp_path, "demo") == {"u": ["blue"]}
    # Certain but conflicting families tie. The primary decision wins.
    assert predict(tmp_path, "demo", primary="large_direct") == {"u": ["green"]}
