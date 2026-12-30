"""Synthetic compact lattice archives. No corpus, transcripts or trained graph required."""

import gzip
import shlex
import shutil
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.asr import kaldi_fusion
from experiments.asr.kaldi_fusion import _ordered_index, _remap, mix, predict, session


def test_scaled_input_checks_each_output_key_and_strips_bookkeeping(tmp_path, monkeypatch):
    inputs = [("scp:one", {b"a", b"b"})]
    result = SimpleNamespace(stdout=b"a 0 1 2\nb 2\n")
    monkeypatch.setattr(kaldi_fusion, "_run", lambda *args, **kwargs: result)
    args = (tmp_path, tmp_path, inputs, [1], {0: "", 1: "", 2: "<unk>"})
    assert kaldi_fusion._decode_scaled(*args) == {"a": ["<unk>"], "b": ["<unk>"]}
    result.stdout = b"a 2\na 2\n"
    with pytest.raises(ValueError, match="duplicate"):
        kaldi_fusion._decode_scaled(*args)
    result.stdout = b"a 2\n"
    with pytest.raises(ValueError, match="Incomplete"):
        kaldi_fusion._decode_scaled(*args)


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


def test_skipped_secondary_lattice_is_rejected_despite_success_and_all_keys(recipe):
    # Keep the primary path valid, but add a loop to the second system's utterance a.
    path = recipe / "exp/vox/decode_vox_demo/lat.1.gz"
    raw = gzip.decompress(path.read_bytes()).replace(b"a \n", b"a \n0 0 1 1,0,1\n")
    path.write_bytes(gzip.compress(raw))
    with pytest.raises(ValueError, match="Could not normalize lattice for system 2, utterance: a"):
        predict(recipe, "demo")


@pytest.mark.parametrize(
    "inputs, missing, failed, error",
    [
        (6, 0, 0, None),
        (5, 1, 0, "1 missing"),
        (6, 0, 1, "1 failed"),
        (5, 0, 0, "5 inputs"),
    ],
)
def test_lattice_combination_totals(inputs, missing, failed, error):
    lines = [
        "WARNING: Weights sum to 1 instead of 1: renormalizing",
        f"LOG: Processed 2 utterances: with a total of {inputs} lattices across 3 different systems",
        (
            f"LOG: Produced output for 2 utterances; {missing} total missing lattices and "
            f"{failed} total lattices had errors in processing."
        ),
    ]
    if error:
        with pytest.raises(ValueError, match=error):
            kaldi_fusion._check_combination(iter(lines), 2, 3)
    else:
        kaldi_fusion._check_combination(iter(lines), 2, 3)
        with pytest.raises(ValueError, match="Missing lattice-combine summary"):
            kaldi_fusion._check_combination(lines[:-1], 2, 3)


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


def test_three_way_fusion_and_session_scope(recipe, monkeypatch):
    shutil.copytree(recipe / "data/lang_books", recipe / "data/lang_large")
    shutil.copytree(recipe / "data/lang_books", recipe / "exp/sat/graph_direct")
    for name in ("large_direct", "direct"):
        shutil.copytree(
            recipe / "exp/sat/decode_books_demo", recipe / f"exp/sat/decode_{name}_demo"
        )
    graph = recipe / "exp/vox/graph_adapt"
    graph.mkdir()
    (graph / "words.txt").write_text("<eps> 0\nblue 5\nred 1\n")
    _shards(
        recipe / "exp/vox/decode_adapt_demo",
        ["fe", "dc", "ab"],
        {k: f"0 1 {5 if k in 'ab' else 1} 0,0,1\n" for k in "abcdef"},
    )
    archives = []
    original = kaldi_fusion._archive

    def track(root, directory, codes, target):
        archives.append(target)
        original(root, directory, codes, target)

    monkeypatch.setattr(kaldi_fusion, "_archive", track)
    expected = {k: ["blue" if k == "a" else "red"] for k in "abcdef"}
    with session(recipe, "demo") as engine:
        assert engine.mix(weight=0.4) == expected
        assert engine.mix(weight=0.7) == {k: ["red"] for k in "abcdef"}
        assert engine.mix(weight=0.4, penalty=0) == expected
        assert len(archives) == 3
        assert engine.mix(primary="direct", weight=0.4) == expected
        assert len(archives) == 4
    assert all(not path.exists() for path in archives)
    assert mix(recipe, "demo", weight=0.4) == expected
    assert len(archives) == 7


def test_full_primary_only_and_word_penalty(recipe):
    # No adapted graph exists here. A zero-weight source must not be read.
    shutil.copytree(recipe / "data/lang_books", recipe / "data/lang_full")
    _shards(
        recipe / "exp/sat/decode_full_demo",
        ["a"],
        {"a": "0 1 1 0,0,1_2\n0 2 1 0,0,1\n2 1 2 0.75,0,2\n"},
    )
    with session(recipe, "demo") as engine:
        assert engine.mix(primary="full", weight=1, penalty=0) == {"a": ["red"]}
        assert engine.mix(primary="full", weight=1) == {"a": ["red", "blue"]}


def test_fourgram_and_trigram_use_separate_lattices_and_vocabularies(recipe):
    for name, word in [("full", "red"), ("fourgram", "green")]:
        model = recipe / f"data/lang_{name}"
        model.mkdir()
        (model / "words.txt").write_text(f"<eps> 0\n{word} 1\n")
        _shards(recipe / f"exp/sat/decode_{name}_demo", ["a"], {"a": "0 1 1 0,0,1\n"})
    with session(recipe, "demo") as engine:
        assert engine.mix(primary="full", weight=1) == {"a": ["red"]}
        assert engine.mix(primary="fourgram", weight=1) == {"a": ["green"]}
        assert engine.mix(primary="full", weight=1) == {"a": ["red"]}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"primary": "vox"},
        {"weight": -1},
        {"weight": 1.1},
        {"weight": float("nan")},
        {"penalty": float("inf")},
    ],
)
def test_invalid_mix_parameters(tmp_path, kwargs):
    with pytest.raises(ValueError):
        mix(tmp_path, "dev", **kwargs)


def test_calibration_blends_matching_graph_names_from_two_fits(recipe):
    other = recipe.parent / "second fit"
    other.mkdir()
    shutil.copyfile(recipe / "path.sh", other / "path.sh")
    shutil.copytree(recipe / "exp/vox/decode_vox_demo", other / "exp/sat/decode_books_demo")
    shutil.copytree(recipe / "exp/vox/graph_vox", other / "data/lang_books")
    source = kaldi_fusion.Source
    with session(recipe, "demo") as engine:
        assert engine.blend({source(recipe, "books"): 2, source(other, "books"): 3}) == {
            k: ["blue" if k in "ace" else "red"] for k in "abcdef"
        }
        assert engine.blend({source(recipe, "books", 18, 1.5): 1}) == {k: ["red"] for k in "abcdef"}
        assert len(engine.archives) == 2 and len(engine.scaled) == 3


def test_calibration_rejects_invalid_sources_and_posteriors(tmp_path):
    source = kaldi_fusion.Source
    for name, value in [("books", 0), ("vox", float("inf")), ("../oops", 1)]:
        with pytest.raises(ValueError):
            source(tmp_path, name, value)
    with session(tmp_path, "demo") as engine:
        for value in (0, -1, float("nan")):
            with pytest.raises(ValueError):
                engine.blend({source(tmp_path, "books"): value})


def test_first_pass_kept_separate_from_adapted_lattices(recipe):
    shutil.copytree(recipe / "data/lang_books", recipe / "exp/sat/graph_direct")
    shutil.copytree(recipe / "exp/sat/decode_books_demo", recipe / "exp/sat/decode_direct_demo")
    _shards(
        recipe / "exp/sat/decode_direct_demo.si",
        ["abcdef"],
        {k: "0 1 2 0,0,1\n" for k in "abcdef"},
    )
    source = kaldi_fusion.Source
    with pytest.raises(ValueError, match="direct"):
        source(recipe, "full", first_pass=True)
    with session(recipe, "demo") as engine:
        assert engine.blend({source(recipe, "direct"): 1})["a"] == ["red"]
        assert engine.blend({source(recipe, "direct", first_pass=True): 1})["a"] == ["blue"]
