"""Synthetic compact lattice archives. No corpus, transcripts or trained graph required."""

import gzip
import shlex
import shutil
from io import BytesIO
from pathlib import Path

import pytest

from experiments.asr.kaldi_fusion import _ordered_index, _remap, predict


def test_relabel_arcs_only():
    raw = b"sample \n0 1 123 2,5,123_3\n1 2 0\n2 0,0,123\n\n"
    mapped = BytesIO()
    _remap(BytesIO(raw), mapped, {123: 42, 0: 0})
    assert mapped.getvalue() == b"sample \n0\t1\t42\t2,5,123_3\n1\t2\t0\n2 0,0,123\n\n"
    with pytest.raises(ValueError, match="Unknown graph word"):
        _remap(BytesIO(raw), BytesIO(), {0: 0})


def test_index_sorted_and_complete(tmp_path):
    path = tmp_path / "index.scp"
    path.write_text("c foo.ark:0\na foo.ark:24\n")
    assert _ordered_index(path) == {b"a", b"c"}
    assert path.read_text() == "a foo.ark:24\nc foo.ark:0\n"
    path.write_text("a foo.ark:0\na foo.ark:24\n")
    with pytest.raises(ValueError, match="Duplicate"):
        _ordered_index(path)
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="Empty"):
        _ordered_index(path)


def _shards(directory, groups, alternatives):
    directory.mkdir(parents=True)
    (directory / "num_jobs").write_text(str(len(groups)))
    for i, keys in enumerate(groups, 1):
        text = "".join(f"{key} \n{alternatives[key]}1 0,0,\n\n" for key in keys)
        (directory / f"lat.{i}.gz").write_bytes(gzip.compress(text.encode()))
    (directory / f"lat.{len(groups) + 1}.gz").write_bytes(b"stale file")


@pytest.fixture
def recipe(tmp_path):
    tools = Path(__file__).resolve().parents[2] / ".cache/kaldi/env/bin"
    if not (tools / "lattice-combine").is_file():
        path = shutil.which("lattice-combine")
        if not path:
            pytest.skip("Kaldi is optional")
        tools = Path(path).parent
    root = tmp_path / "with spaces"
    books = root / "data/lang_books"
    vox = root / "exp/vox/graph_vox"
    books.mkdir(parents=True)
    vox.mkdir(parents=True)
    (root / "path.sh").write_text(f'export PATH={shlex.quote(str(tools))}:"$PATH"\n')
    (books / "words.txt").write_text("<eps> 0\nred 1\nblue 2\n")
    (vox / "words.txt").write_text("<eps> 0\nblue 1\nred 7\n")
    _shards(
        root / "exp/sat/decode_books_demo",
        ["fa", "b", "e", "c", "d"],
        {k: "0 1 1 0,0,1\n" for k in "abcdef"},
    )
    # On odd keys both systems disagree completely, so vox wins 0.6 to 0.4.
    # On even keys vox alone prefers blue but the joint posterior favors red.
    _shards(
        root / "exp/vox/decode_vox_demo",
        ["ad", "cf", "e", "b"],
        {k: "0 1 1 0,0,2\n" + ("" if k in "ace" else "0 1 7 0.4,0,3\n") for k in "abcdef"},
    )
    return root


def test_native_fusion_across_reordered_and_unequal_shards(recipe):
    assert predict(recipe, "demo") == {k: ["blue" if k in "ace" else "red"] for k in "abcdef"}


def test_missing_utterance_is_rejected(recipe):
    (recipe / "exp/vox/decode_vox_demo/num_jobs").write_text("3")
    with pytest.raises(ValueError, match="different utterance"):
        predict(recipe, "demo")


def test_separate_vocabularies_for_large_and_adapted_graphs(recipe):
    for old, new in [
        ("data/lang_books", "data/lang_large"),
        ("exp/vox/graph_vox", "exp/vox/graph_adapt"),
        ("exp/sat/decode_books_demo", "exp/sat/decode_large_direct_demo"),
        ("exp/vox/decode_vox_demo", "exp/vox/decode_adapt_demo"),
    ]:
        (recipe / old).rename(recipe / new)
    assert predict(recipe, "demo", large=True, adapted=True) == {
        k: ["blue" if k in "ace" else "red"] for k in "abcdef"
    }
