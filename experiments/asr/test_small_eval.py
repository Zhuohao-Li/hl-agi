import shutil

import pytest

from experiments.asr import kaldi_data
from experiments.asr import small_eval as bench


def setup(tmp_path, lang, monkeypatch):
    original = tmp_path / "original"
    monkeypatch.setattr(bench, "BASE", original)
    data = original / lang / "data/confirm"
    data.mkdir(parents=True)
    for name in ("wav.scp", "utt2spk", "spk2utt", "text", "id_map.tsv"):
        (data / name).write_text("a a\n")
    (data / "x.ark").write_bytes(b"features")
    for name in ("feats.scp", "cmvn.scp"):
        (data / name).write_text(f"a {data}/x.ark:0\n")
    base = tmp_path / "restore/kaldi"
    models = [base / bench.PRIMARY[lang]]
    if lang == "zh":
        models.append(base / "tree/zh")
    for model in models:
        sat = model / "exp/sat"
        (sat / "graph_direct").mkdir(parents=True)
        for name in (
            *bench.kaldi_size.SAT_FILES,
            "graph_direct/HCLG.fst",
            "graph_direct/words.txt",
        ):
            (sat / name).write_text(name)
        for name in ("utils", "steps", "path.sh"):
            (model / name).touch()

    def decode(root, fit, graph, split, *, sat, nj):
        assert (fit, graph, split, sat, nj) == ("sat", "direct", "confirm", True, 1)
        assert not (root / "data/confirm/text").exists()
        assert not (root / "data/confirm/id_map.tsv").exists()
        for suffix in ("", ".si"):
            folder = root / f"exp/sat/decode_direct_confirm{suffix}"
            folder.mkdir()
            for name in ("lat.1.gz", "num_jobs", "trans.1"):
                (folder / name).write_text("1\n")

    monkeypatch.setattr(bench.kaldi_decode, "decode", decode)
    return base, lang, "confirm", tmp_path / "work"


def test_english_new_language_table_can_reuse_only_matching_search(tmp_path, monkeypatch):
    base, lang, split, work = setup(tmp_path, "en", monkeypatch)
    bench.recognize(base, lang, split, work, nj=1, stage="decode")
    restored = tmp_path / "final/kaldi"
    shutil.copytree(base, restored)
    model = restored / bench.PRIMARY[lang]
    for name in ("lang_books", "lang_fourgram"):
        (model / "data" / name).mkdir(parents=True)

    def rescore(root, split, fourgram):
        assert fourgram and split == "confirm"
        assert (root / "data/lang_fourgram").resolve() == model / "data/lang_fourgram"
        assert (root / "exp/sat/decode_direct_confirm/lat.1.gz").exists()

    monkeypatch.setattr(bench.kaldi_full, "rescore", rescore)
    monkeypatch.setattr(bench.kaldi_full, "single", lambda *args: {"a": ["word"]})

    def score():
        return bench.recognize(restored, lang, split, work, nj=1, stage="score")

    assert score() == {"a": ["word"]}
    for path in (
        model / "exp/sat/graph_direct/HCLG.fst",
        model / "exp/sat/final.mdl",
        bench.BASE / "en/data/confirm/x.ark",
        work / "primary/exp/sat/decode_direct_confirm.si/lat.1.gz",
        work / "primary/exp/sat/decode_direct_confirm/trans.1",
    ):
        content = path.read_bytes()
        path.write_text("changed")
        with pytest.raises(ValueError, match="Changed"):
            score()
        path.write_bytes(content)
    with pytest.raises(FileExistsError):
        bench.recognize(base, lang, split, work, nj=1, stage="decode")


@pytest.mark.parametrize("blend", [False, True])
def test_mandarin_uses_private_character_model(tmp_path, monkeypatch, blend):
    base, lang, split, work = setup(tmp_path, "zh", monkeypatch)
    for name in ("context/zh", "tree/zh"):
        (base / name / "data/lang_dense").mkdir(parents=True)
    method = "blend" if blend else "predict"
    monkeypatch.setattr(bench.kaldi_charlm, method, lambda *args: args)
    *roots, name, cache = bench.recognize(base, lang, split, work, nj=1, blend=blend)
    assert [r.name for r in roots] == (["primary", "secondary"] if blend else ["primary"])
    assert name == split and cache == base.parent / "asr/kaldi_charlm"


def test_confirm_checks_completeness_and_pairs_by_id(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "BASE", tmp_path)
    monkeypatch.setattr(bench, "HERE", tmp_path)
    rows = [(tmp_path / f"{i}.wav", "cat sat", "en", f"1-1-{i}") for i in range(2)]
    monkeypatch.setattr(bench.kaldi_confirm, "records", lambda: rows)
    items = [(p, text, f"confirm-en-{i:03d}", key) for i, (p, text, _, key) in enumerate(rows)]
    kaldi_data.write_rows("en", tmp_path / "en", "confirm", items)
    data = tmp_path / "en/data/confirm"
    for source, target in [("utt2spk", "feats.scp"), ("spk2utt", "cmvn.scp")]:
        shutil.copy(data / source, data / target)
    (tmp_path / "kaldi-deep-en-confirm.csv").write_text(
        "lang,split,id,reference,single\nen,confirm,1-1-1,2,0\nen,confirm,1-1-0,2,1\n"
    )
    hyps = {"confirm-en-000-000000": ["cat"]}
    with pytest.raises(ValueError, match="Incomplete"):
        bench.score("en", "confirm", hyps)
    hyps["confirm-en-001-000001"] = []
    scores = bench.score("en", "confirm", hyps)
    assert [(r["full"], r["final"]) for r in scores] == [(1, 1), (0, 2)]


def test_official_group_counts_and_duplicate_keys_must_match():
    row = {"speaker": "x", "sample": "new", "clips": 3, "reference": 7, "final": 2}

    def pair(rows, baseline):
        return bench._pair(rows, baseline, ("sample", "speaker"), "final")

    assert pair([row], [row]) == [{**row, "full": 2}]
    for name in ("clips", "reference", "sample"):
        with pytest.raises(ValueError, match="Unmatched"):
            pair([{**row, name: 1}], [row])
    with pytest.raises(ValueError, match="repeated"):
        pair([row], [row, row])
    with pytest.raises(ValueError, match="Incomplete"):
        pair([], [row])
