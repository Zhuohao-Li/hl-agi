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
    monkeypatch.setattr(variants.kaldi_full, "rescore", lambda *args: calls.append(args))

    def blend(self, sources):
        assert self.root == root
        assert (root / "data/lang").resolve() == source / "data/lang"
        assert (root / "exp/vox/decode_vox_dev").resolve() == vox / "decode_vox_dev"
        assert not (root / "data" / self.split / "text").exists()
        assert {(s.graph, s.lmwt, w) for s, w in sources.items()} in (
            {("full", 18, 1)},
            {("full", 18, 2), ("vox", None, 1), ("adapt", None, 1)},
        )
        return {"utt": ["a"] if len(sources) > 1 else ["b"]}

    monkeypatch.setattr(variants.kaldi_fusion._Session, "blend", blend)
    variants.rescore(tmp_path, variant)
    assert calls == [(root, "build"), (root, "dev"), (root, "validation")]
    output = capsys.readouterr().out
    assert "full18 dev WER=1/1" in output
    assert "scaled validation WER=0/1" in output
