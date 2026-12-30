import pytest

from experiments.asr import kaldi_variants as variants


def test_stress_fold_and_seed_priority(tmp_path):
    cmu = variants.readings(
        [
            "read R EH1 D # past",
            "read(2) R EH0 D",
            "read(3) R IY1 D",
            "read(4) R AH0 D",
            "read(5) R AE1 D",
            "other-word R EH1 D",
        ],
        {"R", "D", "EH", "IY", "AH"},
    )
    assert cmu == {"read": ["R EH D", "R IY D", "R AH D"]}
    seed = {"read": "R IY D", "<unk>": "SPN"}
    lex = variants.lexicon(seed, cmu, {}, multi=True)
    assert lex == {"read": ["R IY D", "R EH D", "R AH D"], "<unk>": ["SPN"]}
    for name in ("silence_phones", "optional_silence", "nonsilence_phones", "extra_questions"):
        (tmp_path / f"{name}.txt").write_text("test\n")
    target = tmp_path / "out"
    variants.write_dictionary(tmp_path, target, lex)
    assert (target / "lexiconp.txt").read_text().splitlines() == [
        "<unk> 1.0 SPN",
        "read 0.75 R IY D",
        "read 0.125 R EH D",
        "read 0.125 R AH D",
    ]
    assert (target / "lexicon.txt").read_text().splitlines()[1] == "read R IY D"


def test_expansion_only_uses_available_unigrams_and_first_reading():
    seed = {"a": "AH"}
    cmu = {"a": ["AH", "EY"], "b": ["B", "BIY"], "c": ["K"], "d": ["D"], "e": ["IY"]}
    scores = variants.unigrams(
        [
            "\\data\\",
            "\\1-grams:",
            "-1 a",
            "-1 f",
            "-2 d",
            "-3 C 0.5",
            "-3 b",
            "\\2-grams:",
            "-1 e a",
        ]
    )
    assert variants.lexicon(seed, cmu, scores, extra=2) == {"a": ["AH"], "d": ["D"], "b": ["B"]}
    assert variants.lexicon(seed, cmu, scores, multi=True) == {"a": ["AH", "EY"]}
    assert seed == {"a": "AH"}
    with pytest.raises(ValueError, match="unigram"):
        variants.unigrams(["\\2-grams:", "-1 a b"])


def test_coverage_includes_lm_oov_without_using_refs_for_word_selection(
    tmp_path, monkeypatch, capsys
):
    seed = {"a": "AH", "out": "AW T"}
    cmu = {"a": ["AH", "EY"], "b": ["B"], "unseen": ["IY"]}
    monkeypatch.setattr(variants, "sources", lambda _: (seed, cmu, {"a": -1, "b": -2}))
    for split in ("dev", "validation"):
        folder = tmp_path / "en/data" / split
        folder.mkdir(parents=True)
        (folder / "text").write_text("utt a a out b unseen\n")
    variants.coverage(tmp_path)
    output = capsys.readouterr().out
    assert "dev OOV=3/5 multi_tokens=2" in output
    assert "validation OOV=2/5 multi_tokens=0" in output


def test_disambiguation_can_change_but_acoustic_ids_and_topology_must_match(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    for folder in (src, dst):
        folder.mkdir()
        (folder / "topo").write_text("original")
        (folder / "phones.txt").write_text("AA_S 1\n#0 2\n")
    (dst / "phones.txt").write_text("AA_S 1\n#0 2\n#1 3\n")
    variants.check_phones(src, dst)
    (dst / "phones.txt").write_text("AA_S 4\n#0 2\n")
    with pytest.raises(ValueError, match="phone IDs"):
        variants.check_phones(src, dst)
    (dst / "phones.txt").write_text("AA_S 1\n#0 2\n")
    (dst / "topo").write_text("changed")
    with pytest.raises(ValueError, match="topology"):
        variants.check_phones(src, dst)


def test_workspace_must_be_private(tmp_path):
    with pytest.raises(ValueError, match="variant"):
        variants.workspace(tmp_path, "../en")
    with pytest.raises(ValueError, match="built graph"):
        variants.decode(tmp_path, "multi", 2)
    (tmp_path / "variants").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        variants.graph(tmp_path, "expand")


def test_control_copies_verified_model_without_transcripts_or_prior_outputs(tmp_path, monkeypatch):
    source = tmp_path / "scale/en"
    sat = source / "exp/sat"
    (sat / "graph_direct").mkdir(parents=True)
    (sat / "graph_direct/HCLG.fst").write_bytes(b"baseline")
    (sat / "decode_direct_dev").mkdir()
    (source / "train.sha256").write_text("new")
    (sat / ".complete").write_text("old")
    with pytest.raises(ValueError, match="manifest"):
        variants.graph(tmp_path, "control")
    (sat / ".complete").write_text("new")
    for name in (
        "tree",
        "final.mat",
        "final.mdl",
        "final.alimdl",
        "splice_opts",
        "cmvn_opts",
        "phones.txt",
    ):
        (sat / name).write_bytes(b"model")
    monkeypatch.setattr(variants.kaldi_setup, "configure", lambda *_: None)
    variants.graph(tmp_path, "control")
    root = variants.workspace(tmp_path, "control")
    new = root / "exp/sat"
    assert not (root / "data").exists()
    assert not (new / "decode_direct_dev").exists()
    (new / "graph_direct/HCLG.fst").write_bytes(b"modified")
    assert (sat / "graph_direct/HCLG.fst").read_bytes() == b"baseline"
    with pytest.raises(FileExistsError):
        variants.graph(tmp_path, "control")


@pytest.mark.parametrize("variant", ["control", "expand"])
def test_rescore_preserves_variant_word_ids_and_uses_only_requested_vox_lattices(
    tmp_path, monkeypatch, variant, capsys
):
    root = variants.workspace(tmp_path, variant)
    graph = root / "exp/sat/graph_direct"
    graph.mkdir(parents=True)
    (graph / "HCLG.fst").write_bytes(b"graph")
    source = tmp_path / "scale/en" if variant == "control" else root
    for name in ("lang", "lang_books"):
        (source / "data" / name).mkdir(parents=True)
    vox = tmp_path / "en/exp/vox"
    for name in ("vox", "adapt"):
        (vox / f"graph_{name}").mkdir(parents=True)
    for split in ("dev", "validation"):
        for name in ("vox", "adapt"):
            (vox / f"decode_{name}_{split}").mkdir()
        folder = tmp_path / "en/data" / split
        folder.mkdir(parents=True)
        (folder / "text").write_text("utt a\n")
        (folder / "id_map.tsv").write_text("utt original\n")
    calls = []
    monkeypatch.setattr(variants.kaldi_full, "build", lambda path: calls.append((path, "build")))
    monkeypatch.setattr(
        variants.kaldi_full, "rescore", lambda *args, fourgram: calls.append((*args, fourgram))
    )

    def blend(self, sources):
        assert self.root == root
        assert (root / "data/lang").resolve() == source / "data/lang"
        assert (root / "exp/vox/decode_vox_dev").resolve() == vox / "decode_vox_dev"
        assert not (root / "data" / self.split / "text").exists()
        assert {(s.graph, s.lmwt, w) for s, w in sources.items()} in (
            {(lm, 18, 1)},
            {(lm, 18, 2), ("vox", None, 1), ("adapt", None, 1)},
        )
        return {"utt": ["a"] if len(sources) > 1 else ["b"]}

    monkeypatch.setattr(variants.kaldi_fusion._Session, "blend", blend)
    lm = "full"
    variants.rescore(tmp_path, variant)
    assert calls == [(root, "build"), (root, "dev", False), (root, "validation", False)]
    output = capsys.readouterr().out
    assert "full18 dev WER=1/1" in output
    assert "scaled validation WER=0/1" in output
    assert "paired=1 better=1 same=0 worse=0" in output
    lm = "fourgram"
    variants.paired(tmp_path, root, variant, "dev", fourgram=True)
    assert calls[-1] == (root, "dev", True)


def test_transfer_requires_matching_tree_and_actual_transitions(tmp_path, monkeypatch):
    graph = variants.workspace(tmp_path, "expand")
    wide = tmp_path / "wide/en"
    for root, stamp in ((tmp_path / "scale/en", "initial"), (wide, "wide"), (graph, "initial")):
        sat = root / "exp/sat"
        sat.mkdir(parents=True)
        (sat / ".complete").write_text(stamp)
        (root / "train.sha256").write_text(stamp)
        for name in (*variants.FIXED, *variants.MODELS):
            (sat / name).write_bytes(b"same")
        lang = root / "data/lang"
        lang.mkdir(parents=True)
        (lang / "phones.txt").write_text("AH 1\n")
        (lang / "topo").write_text("same")
    (graph / "exp/sat/graph_direct").mkdir()
    (graph / "exp/sat/graph_direct/words.txt").write_text("a 1\n")
    for name in ("lang_books", "lang_full", "lang_fourgram"):
        (graph / "data" / name).mkdir()
        (graph / "data" / name / "words.txt").write_text("a 1\n")
    for name, archive in (
        ("lang_full", "3-gram.pruned.1e-7.arpa.gz"),
        ("lang_fourgram", "4-gram.arpa.gz"),
    ):
        (graph / "data" / name / "source.md5").write_text(
            f"{variants.kaldi_full.CHECKSUMS[archive]}  {archive}\n"
        )
    monkeypatch.setattr(variants.kaldi_setup, "configure", lambda *_: None)
    monkeypatch.setattr(variants, "transitions", lambda _, path: path.read_bytes())
    for name in ("tree", "final.mat", "final.mdl", "final.alimdl"):
        file = wide / "exp/sat" / name
        file.write_bytes(b"changed")
        with pytest.raises(ValueError, match="Incompatible"):
            variants.transfer(tmp_path, "expand", "wide")
        file.write_bytes(b"same")
    target = variants.transfer(tmp_path, "expand", "wide")
    assert (target / "exp/sat/final.mdl").resolve() == wide / "exp/sat/final.mdl"
    assert (target / "exp/sat/graph_direct").resolve() == graph / "exp/sat/graph_direct"
    assert (target / "data/lang_full").resolve() == graph / "data/lang_full"
    assert not (target / "data/lang_fourgram").exists()
    assert variants.transfer(tmp_path, "expand", "wide", fourgram=True) == target
    assert (target / "data/lang_fourgram").resolve() == graph / "data/lang_fourgram"
    (graph / "data/lang_full/source.md5").write_text("changed")
    with pytest.raises(ValueError, match="ConstArpa"):
        variants.transfer(tmp_path, "expand", "wide")


def test_evaluate_requires_explicit_allowed_split_and_parent(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Expected scale"):
        variants.evaluate(tmp_path, "expand", "other", "dev", 1)
    with pytest.raises(ValueError, match="Expected dev"):
        variants.evaluate(tmp_path, "expand", "scale", "other", 1)
    calls = []
    target = tmp_path / "evaluation"
    monkeypatch.setattr(variants, "transfer", lambda *args, fourgram: target)
    monkeypatch.setattr(variants, "direct", lambda *args: calls.append(args))
    monkeypatch.setattr(variants, "paired", lambda *args, fourgram: calls.append(args))
    variants.evaluate(tmp_path, "expand", "scale", "confirm", 2)
    assert calls == [
        (target, tmp_path / "en/data/confirm", "confirm", 2),
        (tmp_path, target, "scale/expand", "confirm"),
    ]


def test_compare_lms_with_one_shared_acoustic_search(tmp_path, monkeypatch):
    calls = []
    root = tmp_path / "english"

    def transfer(*args, fourgram):
        calls.append(("transfer", fourgram))
        return root

    monkeypatch.setattr(variants, "transfer", transfer)
    monkeypatch.setattr(variants, "direct", lambda *a: calls.append(("decode", a[0])))
    monkeypatch.setattr(
        variants, "paired", lambda *a, fourgram: calls.append(("compare", a[1], fourgram))
    )
    variants.evaluate(tmp_path, "expand", "deep", "validation", 4, both=True)
    assert calls == [
        ("transfer", False),
        ("transfer", True),
        ("decode", root),
        ("compare", root, False),
        ("compare", root, True),
    ]


def test_deep_rebuild_is_private_and_only_reuses_expanded_language_inputs(tmp_path, monkeypatch):
    trained = tmp_path / "deep/en"
    source = variants.workspace(tmp_path, "expand")
    for folder in (trained / "data/lang", source / "data/lang_books"):
        folder.mkdir(parents=True)
        (folder / "topo").write_text("topology")
        (folder / "phones.txt").write_text("AH_S 1\n#0 2\n")
    books = source / "data/lang_books"
    (books / "words.txt").write_text("expanded 1\n")
    (books / "tmp").mkdir()
    (books / "tmp/LG.fst").write_bytes(b"old LG")
    for name, archive in (
        ("lang_full", "3-gram.pruned.1e-7.arpa.gz"),
        ("lang_fourgram", "4-gram.arpa.gz"),
    ):
        folder = source / "data" / name
        folder.mkdir()
        (folder / "source.md5").write_text(f"{variants.kaldi_full.CHECKSUMS[archive]} {archive}")
        (folder / "words.txt").write_text("expanded 1\n")
    sat = trained / "exp/sat"
    (sat / "graph_direct").mkdir(parents=True)
    (sat / "graph_direct/HCLG.fst").write_bytes(b"original vocabulary")
    (trained / "train.sha256").write_text("deep")
    (sat / ".complete").write_text("deep")
    for name in (*variants.FIXED, *variants.MODELS):
        (sat / name).write_bytes(b"deep")
    old = source / "exp/sat/graph_direct"
    old.mkdir(parents=True)
    (old / "HCLG.fst").write_bytes(b"old tree")
    monkeypatch.setattr(variants.kaldi_setup, "configure", lambda *_: None)

    def compile_graph(root, lang):
        cache = root / "data/lang_books/tmp"
        assert lang == "en" and not cache.exists()
        cache.mkdir()
        (cache / "LG.fst").write_bytes(b"new LG")
        assert (root / "exp/sat/tree").read_bytes() == b"deep"
        out = root / "exp/sat/graph_direct"
        out.mkdir()
        (out / "words.txt").write_text("expanded 1\n")
        (out / "HCLG.fst").write_bytes(b"new tree, expanded words")

    monkeypatch.setattr(variants.kaldi_tree, "graph", compile_graph)
    words = source / "data/lang_fourgram/words.txt"
    words.write_text("expanded 2\n")
    with pytest.raises(ValueError, match="word IDs"):
        variants.graph(tmp_path, "expand", "deep")
    assert not (tmp_path / "variants/en/deep/expand").exists()
    words.write_text("expanded 1\n")
    root = variants.graph(tmp_path, "expand", "deep")
    assert root == tmp_path / "variants/en/deep/expand"
    assert (books / "tmp/LG.fst").read_bytes() == b"old LG"
    assert (old / "HCLG.fst").read_bytes() == b"old tree"
    assert (sat / "graph_direct/HCLG.fst").read_bytes() == b"original vocabulary"
    assert variants.transfer(tmp_path, "expand", "deep") == root
    assert variants.transfer(tmp_path, "expand", "deep", fourgram=True) == root
    with pytest.raises(FileExistsError):
        variants.graph(tmp_path, "expand", "deep")
    (sat / "final.mdl").write_bytes(b"retrained")
    with pytest.raises(ValueError, match="acoustic fit"):
        variants.transfer(tmp_path, "expand", "deep")
    (sat / "final.mdl").write_bytes(b"deep")
    (root / "exp/sat/graph_direct/HCLG.fst").write_bytes(b"old tree")
    with pytest.raises(ValueError, match="deep graph"):
        variants.transfer(tmp_path, "expand", "deep")


def test_deep_graph_rejects_other_vocabularies_and_mismatched_phone_ids(tmp_path):
    with pytest.raises(ValueError, match="expanded lexicon"):
        variants.graph(tmp_path, "control", "deep")
    for name, index in (("deep/en/data/lang", 1), ("variants/en/expand/data/lang_books", 2)):
        folder = tmp_path / name
        folder.mkdir(parents=True)
        (folder / "phones.txt").write_text(f"AA_S {index}\n")
    with pytest.raises(ValueError, match="phone IDs"):
        variants.graph(tmp_path, "expand", "deep")
    assert not (tmp_path / "variants/en/deep/expand").exists()
