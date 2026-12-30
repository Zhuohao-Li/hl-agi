import csv

import pytest

from experiments.asr import kaldi_official_run as bench


def test_decode_stages_check_exports_and_isolate_the_two_branches(tmp_path, monkeypatch):
    checks = []
    calls = []
    features = []
    monkeypatch.setattr(bench.kaldi_recipe, "features", lambda *a: features.append(a))
    monkeypatch.setattr(
        bench.kaldi_breakdown,
        "verify_export",
        lambda base, lang, require_features: checks.append((lang, require_features)),
    )
    monkeypatch.setattr(
        bench.kaldi_scale_decode, "decode", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    for stage in ("shared", "primary", "companion"):
        bench.decode(tmp_path, "zh", stage, 3)
    assert features == [(tmp_path / "zh", "zh", "official", 3)]
    assert checks == [("zh", None), ("zh", True), ("zh", True), ("zh", True)]
    assert [args[1] for args, _ in calls] == [bench.MANDARIN, "tree"]
    assert all(args[3] == "official" for args, _ in calls)
    assert calls[0][1] == calls[1][1] == {"graphs": "direct"}
    with pytest.raises(ValueError):
        bench.decode(tmp_path, "en", "companion", 3)


def test_english_uses_the_single_fourgram_path(tmp_path, monkeypatch):
    calls = []
    root = tmp_path / "variants/en" / bench.ENGLISH / "expand"

    def transfer(base, graph, system, fourgram):
        assert (base, graph, system, fourgram) == (tmp_path, "expand", bench.ENGLISH, True)
        return root

    monkeypatch.setattr(bench.kaldi_breakdown, "verify_export", lambda *a, **k: None)
    monkeypatch.setattr(bench.kaldi_variants, "transfer", transfer)
    monkeypatch.setattr(bench.kaldi_variants, "direct", lambda *a: calls.append(a))
    monkeypatch.setattr(
        bench.kaldi_full, "rescore", lambda *a, fourgram: calls.append((*a, fourgram))
    )
    monkeypatch.setattr(bench.kaldi_full, "single", lambda *a: a)
    bench.decode(tmp_path, "en", "primary", 8)
    assert calls == [(root, tmp_path / "en/data/official", "official", 8), (root, "official", True)]
    assert bench.predict(tmp_path, "en", "official") == (root, "official")


def test_require_all_stages_from_the_same_features(tmp_path, monkeypatch):
    data = tmp_path / "zh/data/official"
    data.mkdir(parents=True)
    for name in ("wav.scp", "feats.scp", "cmvn.scp"):
        (data / name).write_text(name)
    calls = []
    monkeypatch.setattr(bench, "decode", lambda *a: calls.append(a[-2:]))
    monkeypatch.setattr(bench, "report", lambda *a: "computed")
    monkeypatch.setattr(bench, "save", lambda *a: calls.append(a[-1]))

    def stage(name):
        bench.run(tmp_path, "zh", name, tmp_path)

    with pytest.raises(ValueError, match="shared"):
        stage("primary")
    stage("shared")
    stage("primary")
    with pytest.raises(ValueError, match="companion"):
        stage("score")
    stage("companion")
    stage("score")
    assert calls == [("shared", 8), ("primary", 8), ("companion", 8), "computed"]
    (data / "feats.scp").write_text("other")
    with pytest.raises(ValueError, match="shared"):
        stage("score")
    stage("shared")
    with pytest.raises(ValueError, match="primary"):
        stage("score")


def test_blind_subset_reuses_full_predictions(tmp_path, monkeypatch):
    calls = []
    data = tmp_path / "en/data/blind"
    data.mkdir(parents=True)
    (data / "id_map.tsv").write_text("b 4-5-6\n")
    (data / "text").write_text("b cat sat\n")

    def predict(base, lang, split):
        calls.append(split)
        return {"o": ["cat", "sat"]}

    def score(base, lang, predicted):
        assert calls == ["official", "blind"] and predicted == {"o": ["cat", "sat"]}
        return [
            {
                "id": "4-5-6",
                "lang": lang,
                "sample": "blind",
                "reference": 2,
                "recognized": 2,
                "final": 0,
            },
            {
                "id": "4-5-7",
                "lang": lang,
                "sample": "new",
                "reference": 3,
                "recognized": 4,
                "final": 2,
            },
        ]

    monkeypatch.setattr(bench, "predict", predict)
    monkeypatch.setattr(
        bench.kaldi_control,
        "original",
        lambda base, lang, nj: calls.append("blind") or {"b": ["cat"]},
    )
    monkeypatch.setattr(bench.kaldi_breakdown, "score", score)
    monkeypatch.setattr(bench.kaldi_breakdown, "verify_export", lambda *a: {"b": "4-5-6"})
    tables = bench.report(tmp_path, "en")
    bench.save(tmp_path, "en", tables)
    with (tmp_path / "blind-en.csv").open() as f:
        (row,) = csv.DictReader(f)
        assert (row["id"], row["seed"], row["final"]) == ("4-5-6", "1", "0")
    assert sum(r["clips"] for r in tables["official"]) == 2
