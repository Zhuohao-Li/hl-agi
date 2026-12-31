import csv
import json
import shutil
import sys

import pytest

from experiments.asr import kaldi_data
from experiments.asr import small_eval as bench


def test_official_histogram_distinguishes_utterance_mean_and_total_rate(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(bench, "HERE", tmp_path)
    (tmp_path / "kaldi-official-en.csv").write_text(
        "lang,sample,speaker,clips,reference,final\nen,new,8,3,12,3\n"
    )
    counts = [(10, 10, 0), (1, 2, 2), (1, 2, 2)]
    # The two one-word utterances have 200% WER due to insertions.
    records = [
        {
            "lang": "en",
            "sample": "new",
            "id": f"8-3-{i}",
            "reference": n,
            "recognized": m,
            "final": e,
        }
        for i, (n, m, e) in enumerate(counts)
    ]
    monkeypatch.setattr(bench.kaldi_breakdown, "score", lambda *args: records)
    monkeypatch.setattr(bench, "recognize", lambda *a, **kw: {r["id"]: [] for r in records})
    main = tmp_path / "scores.csv"
    histogram = tmp_path / "details" / "counts.csv"
    argv = [
        "score",
        "en",
        "--base",
        str(tmp_path),
        "--split",
        "official",
        "--output",
        str(main),
        "--histogram",
        str(histogram),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()
    text = capsys.readouterr().out
    assert "1/3, unweighted mean error rate 133.3333%" in text
    assert "small 4/12 (33.33%)" in text
    assert histogram.read_text().splitlines() == [
        "lang,protocol,sample,reference,errors,clips",
        "en,isolated,new,1,2,2",
        "en,isolated,new,10,0,1",
    ]
    with main.open() as f:
        assert next(csv.DictReader(f))["final"] == "4"
    argv.append("--per-wav")
    bench.main()
    for path in (main, histogram):
        with path.open() as f:
            assert next(csv.DictReader(f))["features"] == "per-wav"
    argv.pop()
    argv.append("--sessions")
    bench.main()
    assert "offline-speaker" in histogram.read_text()
    argv[-2] = str(main)
    with pytest.raises(SystemExit):
        bench.main()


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
        (sat / "graph_direct/phones").mkdir(parents=True)
        for name in (
            *bench.kaldi_size.SAT_FILES,
            "graph_direct/HCLG.fst",
            "graph_direct/words.txt",
            "graph_direct/phones/silence.csl",
        ):
            (sat / name).write_text(name)
        old = model / ("data/lang_books" if lang == "en" else "data/lang_dense")
        old.mkdir(parents=True)
        (old / "words.txt").write_text("graph_direct/words.txt")
        (old / "G.fst").write_text("first-pass LM")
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


def test_calibration_replays_only_checked_anonymous_practice_lattices(tmp_path, monkeypatch):
    from experiments.asr import kaldi_calibration_fit as calibration
    from experiments.asr import kaldi_clean_dev

    base, lang, _, work = setup(tmp_path, "en", monkeypatch)
    development = tmp_path / "dev"
    data = development / "practice/data/practice"
    shutil.copytree(bench.BASE / "en/data/confirm", data)
    monkeypatch.setitem(kaldi_clean_dev.SPLITS, "practice", (1, 1))
    model = base / bench.PRIMARY[lang]
    (model / "data/lang_fourgram").mkdir()

    def search(root, fit, graph, split, *, sat, nj):
        assert split == "practice"
        for suffix in ("", ".si"):
            folder = root / f"exp/sat/decode_direct_practice{suffix}"
            folder.mkdir()
            for name in ("lat.1.gz", "num_jobs", "trans.1"):
                (folder / name).write_text("1\n")

    def rescore(root, split, *, fourgram):
        assert split == "practice" and fourgram
        assert (root / "data/lang_fourgram").samefile(model / "data/lang_fourgram")
        assert not (root / "data/practice/text").exists()
        (root / "exp/sat/decode_fourgram_practice").mkdir()

    def learn(inputs, *, practice):
        ((root, split, labels),) = inputs
        assert labels == data and split == "practice" and practice
        assert (root / "exp/sat/decode_fourgram_practice").exists()
        return (1, 2, 3)

    monkeypatch.setattr(bench.kaldi_decode, "decode", search)
    monkeypatch.setattr(bench.kaldi_full, "rescore", rescore)
    monkeypatch.setattr(calibration, "fit", learn)
    bench._search(base, data, lang, "practice", work, 1, "decode")
    assert calibration.from_search(base, development, work) == (1, 2, 3)
    assert not (work / "primary/exp/sat/decode_fourgram_practice").exists()
    (work / "primary/exp/sat/decode_direct_practice/lat.1.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="lattices"):
        calibration.from_search(base, development, work)


def test_english_new_language_table_can_reuse_only_matching_search(tmp_path, monkeypatch):
    base, lang, split, work = setup(tmp_path, "en", monkeypatch)
    bench.recognize(base, lang, split, work, nj=1, stage="decode")
    restored = tmp_path / "final/kaldi"
    shutil.copytree(base, restored)
    model = restored / bench.PRIMARY[lang]
    (model / "data/lang_fourgram").mkdir()

    def gated(root, split):
        assert split == "confirm"
        assert (root / "data/lang_fourgram").resolve() == model / "data/lang_fourgram"
        assert (root / "exp/sat/decode_direct_confirm/lat.1.gz").exists()

        return {"a": ["word"]}

    monkeypatch.setattr(bench.kaldi_full, "gated", gated)

    def score():
        return bench.recognize(restored, lang, split, work, nj=1, stage="score")

    assert score() == {"a": ["word"]}
    for path in (
        model / "exp/sat/graph_direct/HCLG.fst",
        model / "exp/sat/graph_direct/phones/silence.csl",
        model / "data/lang_books/G.fst",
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


def test_development_reranker_subtracts_the_sealed_first_pass(tmp_path, monkeypatch):
    from experiments.asr import small_graph

    base, lang, split, work = setup(tmp_path, "en", monkeypatch)
    old = base / bench.PRIMARY[lang] / "data/lang_books"
    for name in small_graph._FILES:
        if not (old / name).exists():
            (old / name).parent.mkdir(exist_ok=True)
            (old / name).write_text(name)
    candidate = tmp_path / "candidate"
    target = candidate / bench.PRIMARY[lang] / "data"
    other = shutil.copytree(old, target / "lang_books")
    (other / "G.fst").write_bytes(b"other grammar")
    new = target / "lang_fourgram"
    new.mkdir()
    shutil.copyfile(old / "words.txt", new / "words.txt")
    (new / "G.carpa").write_bytes(b"new table")
    data = bench.BASE / "en/data" / split
    bench._search(base, data, lang, split, work, 1, "decode")

    def gated(root, _):
        assert (root / "data/lang_books/G.fst").samefile(old / "G.fst")
        assert (root / "data/lang_fourgram/G.carpa").samefile(new / "G.carpa")
        assert not (root / "data/confirm/text").exists()
        return {"a": ["candidate"]}

    monkeypatch.setattr(bench.kaldi_full, "gated", gated)

    def score(stage="score", name=split):
        return bench._search(base, data, lang, name, work, 1, stage, rerank=candidate)

    assert score() == {"a": ["candidate"]}
    for stage, part in (("both", split), ("score", "official")):
        with pytest.raises(ValueError, match="development score"):
            score(stage, part)
    for path, reason in (
        (new / "words.txt", "reranking table"),
        (other / "L_disambig.fst", "lexicon"),
        (old / "G.fst", "Changed models"),
    ):
        before = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match=reason):
            score()
        path.write_bytes(before)


def test_older_search_requires_a_known_graph_and_original_source_hashes(tmp_path, monkeypatch):
    base, lang, split, work = setup(tmp_path, "en", monkeypatch)
    bench.recognize(base, lang, split, work, nj=1, stage="decode")
    stamp = work / "decode.json"
    record = json.loads(stamp.read_text())
    files = record["files"]
    grammar = files.pop("primary/G.fst")
    silence = files.pop("primary/graph_direct/phones/silence.csl")
    stamp.write_text(json.dumps(record))
    model = base / bench.PRIMARY[lang]
    data = bench.BASE / "en/data/confirm"

    def verify():
        bench.verify_search({"primary": model}, data, lang, split, work, 1)

    with pytest.raises(ValueError, match="Changed"):
        verify()
    graph = files["primary/graph_direct/HCLG.fst"]
    monkeypatch.setitem(bench._V5_INPUTS, graph, (grammar, silence))
    verify()
    (model / "data/lang_books/G.fst").write_text("changed")
    with pytest.raises(ValueError, match="Changed"):
        verify()
    (model / "data/lang_books/words.txt").write_text("changed")
    with pytest.raises(ValueError, match="vocabulary"):
        verify()
    assert json.loads(stamp.read_text()) == record


@pytest.mark.parametrize("blend", [False, True])
def test_mandarin_uses_private_character_model(tmp_path, monkeypatch, blend):
    base, lang, split, work = setup(tmp_path, "zh", monkeypatch)
    method = "blend" if blend else "predict"
    monkeypatch.setattr(bench.kaldi_charlm, method, lambda *args: args)
    *roots, name, cache = bench.recognize(base, lang, split, work, nj=1, blend=blend)
    assert [r.name for r in roots] == (["primary", "secondary"] if blend else ["primary"])
    assert name == split and cache == base.parent / "asr/kaldi_charlm"


@pytest.mark.parametrize("split", ["confirm", "validation"])
def test_dev_checks_completeness_and_pairs_by_id_when_available(tmp_path, monkeypatch, split):
    monkeypatch.setattr(bench, "BASE", tmp_path)
    monkeypatch.setattr(bench, "HERE", tmp_path)
    rows = [(tmp_path / f"{i}.wav", "cat sat", "en", f"1-1-{i}") for i in range(2)]
    monkeypatch.setattr(getattr(bench, f"kaldi_{split}"), "records", lambda: rows)
    items = [(p, text, f"{split}-en-{i:03d}", key) for i, (p, text, _, key) in enumerate(rows)]
    kaldi_data.write_rows("en", tmp_path / "en", split, items)
    data = tmp_path / "en/data" / split
    for source, target in [("utt2spk", "feats.scp"), ("spk2utt", "cmvn.scp")]:
        shutil.copy(data / source, data / target)
    (tmp_path / "kaldi-deep-en-confirm.csv").write_text(
        "lang,split,id,reference,single\nen,confirm,1-1-1,2,0\nen,confirm,1-1-0,2,1\n"
    )
    hyps = {f"{split}-en-000-000000": ["cat"]}
    with pytest.raises(ValueError, match="Incomplete"):
        bench.score("en", split, hyps)
    hyps[f"{split}-en-001-000001"] = []
    scores = bench.score("en", split, hyps)
    assert [r["final"] for r in scores] == [1, 2]
    if split == "confirm":
        assert [r["full"] for r in scores] == [1, 0]
    else:
        assert all("full" not in r for r in scores)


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


@pytest.mark.parametrize(
    ("lang", "first", "second", "third"),
    [
        ("en", "42-7-1", "42-8-2", "421-8-1"),
        ("zh", "BAC009S0165W0001", "BAC009S0165W0002", "BAC009S0166W0001"),
    ],
)
def test_speaker_groups_are_anonymous_and_reference_free(tmp_path, lang, first, second, third):
    (tmp_path / "feats.scp").write_text("a x\nb y\nc z\n")
    ids = tmp_path / "id_map.tsv"
    ids.write_text(f"c {third}\nb {second}\na {first}\n")
    assert bench._groups(tmp_path, lang) == {
        "utt2spk": "a session-0000\nb session-0000\nc session-0001\n",
        "spk2utt": "session-0000 a b\nsession-0001 c\n",
    }
    ids.write_text(f"a {first}\nb {second}\nc {first}\n")
    with pytest.raises(ValueError, match="Repeated source"):
        bench._groups(tmp_path, lang)
    ids.write_text(f"a {first}\nb {second}\n")
    with pytest.raises(ValueError, match="Missing speaker"):
        bench._groups(tmp_path, lang)


def test_offline_session_has_own_statistics_and_cannot_replay_as_isolated(tmp_path, monkeypatch):
    base, lang, split, work = setup(tmp_path, "en", monkeypatch)
    source = bench.BASE / lang / "data" / split
    (source / "id_map.tsv").write_text("a 24-3-1\n")

    def cmvn(model, command, target):
        assert "compute-cmvn-stats" in command
        assert not (target / "text").exists()
        assert (target / "spk2utt").read_text() == "session-0000 a\n"
        (target / "cmvn.ark").write_bytes(b"session CMVN")
        (target / "cmvn.scp").write_text(f"session-0000 {target}/cmvn.ark:0\n")

    monkeypatch.setattr(bench.kaldi_fusion, "_run", cmvn)
    bench.recognize(base, lang, split, work, nj=1, sessions=True, stage="decode")
    assert (source / "utt2spk").read_text() == "a a\n"
    with pytest.raises(ValueError, match="Changed models"):
        bench.recognize(base, lang, split, work, nj=1, stage="score")
    monkeypatch.setattr(bench, "_predict", lambda *args: {"a": []})
    assert bench.recognize(base, lang, split, work, nj=1, sessions=True, stage="score") == {"a": []}
    (work / "session/spk2utt").write_text("session-0001 a\n")
    with pytest.raises(ValueError, match="Changed session"):
        bench.recognize(base, lang, split, work, nj=1, sessions=True, stage="score")


@pytest.mark.parametrize("language", ["zh", "en"])
def test_individual_features_require_isolated_audio(tmp_path, monkeypatch, language):
    args = setup(tmp_path, language, monkeypatch)
    with pytest.raises(ValueError, match="isolated speech"):
        bench.recognize(*args, nj=1, sessions=True, per_wav=True)


def embedded_tools(base):
    from experiments.asr import small_native

    (base.parent / ".ready").write_text("package en zh native assets=example\n")
    for name in (small_native.BIN, small_native.LIB):
        path = base.parent / "native" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)


@pytest.mark.parametrize("language", ["zh", "en"])
@pytest.mark.parametrize("change", ["bin/hl-kaldi", "lib/libfst.26.dylib", "host"])
def test_search_binds_decoder_even_for_cached_batch_features(
    tmp_path, monkeypatch, language, change
):
    base, lang, split, old = setup(tmp_path, language, monkeypatch)
    embedded_tools(base)
    bench.recognize(base, lang, split, old, nj=1, stage="decode")
    if change == "host":
        (base.parent / ".ready").write_text("package en zh assets=example\n")
    else:
        (base.parent / "native" / change).write_text("different decoder")
    with pytest.raises(ValueError, match="Changed"):
        bench.recognize(base, lang, split, old, nj=1, stage="score")
    with pytest.raises(ValueError, match="First-pass"):
        bench.recognize(base, lang, split, tmp_path / "retry", nj=1, first_pass=old, stage="decode")


@pytest.mark.parametrize("language", ["zh", "en"])
@pytest.mark.parametrize("embedded", [False, True])
def test_individual_features_must_match_in_all_stages(tmp_path, monkeypatch, language, embedded):
    from experiments.asr import kaldi_independent

    base, lang, split, old = setup(tmp_path, language, monkeypatch)
    calls = []

    if embedded:
        embedded_tools(base)

    def extract(data, target, config, *, pitch_config, reuse, native):
        assert native == (base.parent / "native" if embedded else None)
        assert data == bench.BASE / lang / "data" / split
        assert config == base / bench.PRIMARY[lang] / "conf/mfcc.conf"
        assert pitch_config == (config.with_name("pitch.conf") if language == "zh" else None)
        calls.append(reuse)
        if not reuse:
            shutil.copytree(data, target)
            (target / "source.sha256").write_text("fresh")
        return target.resolve()

    def adapt(root, *args, **options):
        assert options["first_pass"]
        path = root / "exp/sat/decode_direct_confirm"
        assert path.with_suffix(".si").samefile(old / "primary/exp/sat/decode_direct_confirm.si")
        path.mkdir()
        for name in ("lat.1.gz", "num_jobs", "trans.1"):
            (path / name).write_text("1\n")

    monkeypatch.setattr(kaldi_independent, "prepare", extract)
    monkeypatch.setattr(bench.kaldi_full, "gated", lambda *_: {"a": []})
    monkeypatch.setattr(bench.kaldi_charlm, "predict", lambda *_: {"a": []})
    (base / bench.PRIMARY[lang] / "data/lang_fourgram").mkdir()
    bench.recognize(base, lang, split, old, nj=1, per_wav=True, stage="decode")
    monkeypatch.setattr(bench.kaldi_decode, "decode", adapt)
    work = tmp_path / "second"
    bench.recognize(base, lang, split, work, nj=1, per_wav=True, first_pass=old)
    assert bench.recognize(base, lang, split, work, nj=1, per_wav=True, stage="score") == {"a": []}
    assert calls == [False, True, True]
    with pytest.raises(ValueError, match="Changed"):
        bench.recognize(base, lang, split, work, nj=1, stage="score")
    (old / "per-wav/source.sha256").write_text("mismatch")
    with pytest.raises(ValueError, match="Changed"):
        bench.recognize(base, lang, split, work, nj=1, per_wav=True, stage="score")


def test_first_pass_checksums_and_basis_invalidation(tmp_path, monkeypatch):
    base, lang, split, old = setup(tmp_path, "en", monkeypatch)
    bench.recognize(base, lang, split, old, nj=1, stage="decode")
    basis = base / bench.PRIMARY[lang] / "exp/sat/graph_direct/basis.mat"
    basis.write_bytes(b"directions")
    work = tmp_path / "basis"

    def adapt(root, model, graph, split, **options):
        assert options == {"nj": 1, "sat": True, "basis": True, "first_pass": True}
        path = root / "exp/sat/decode_direct_confirm"
        assert path.with_suffix(".si").samefile(old / "primary/exp/sat/decode_direct_confirm.si")
        path.mkdir()
        for name in ("lat.1.gz", "num_jobs", "trans.1"):
            (path / name).write_text("1\n")

    monkeypatch.setattr(bench.kaldi_decode, "decode", adapt)
    bench.recognize(base, lang, split, work, nj=1, first_pass=old, stage="decode")
    marker = basis.with_name("refine")
    marker.touch()
    with pytest.raises(ValueError, match="Changed"):
        bench.recognize(base, lang, split, work, nj=1, stage="score")
    marker.unlink()
    basis.write_bytes(b"new")
    with pytest.raises(ValueError, match="Changed"):
        bench.recognize(base, lang, split, work, nj=1, stage="score")
    (old / "primary/exp/sat/decode_direct_confirm.si/lat.1.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="lattice mismatch"):
        bench.recognize(base, lang, split, tmp_path / "bad", nj=1, first_pass=old, stage="decode")
    (basis.parent / "HCLG.fst").write_bytes(b"other")
    with pytest.raises(ValueError, match="feature mismatch"):
        bench.recognize(base, lang, split, tmp_path / "bad2", nj=1, first_pass=old, stage="decode")


@pytest.mark.parametrize("single", [False, True])
def test_package_matches_cache_code_and_listen_mode(tmp_path, single):
    from zipfile import ZipFile

    from experiments.asr import small_run

    app = tmp_path / "test.pyz"
    base = tmp_path / "kaldi"
    base.mkdir()
    ready = tmp_path / ".ready"
    marker = "zh_graph/single" if single else "acoustic/tree.sat"
    with ZipFile(app, "w") as z:
        z.writestr(marker, b"")
        z.writestr("experiments/asr/kaldi_decode.py", (bench.HERE / "kaldi_decode.py").read_bytes())
    key = small_run._key(app)
    flags = "en zh single-zh" if single else "en zh"
    ready.write_text(f"{key} {flags}\n")
    expected = {"package_sha256": key, "package_bytes": app.stat().st_size}
    assert bench._release(app, base, "zh", False, False) == (not single, expected)
    assert bench._release(app, base, "zh", True, False) == (False, expected)
    assert bench._release(app, base, "en", False, False) == (False, expected)
    with pytest.raises(ValueError, match="--blend"):
        bench._release(app, base, "zh", True, True)
    ready.write_text(f"{key} en\n")
    with pytest.raises(ValueError, match="Wrong package"):
        bench._release(app, base, "zh", False, False)
    ready.write_text(f"{key} zh" + ("" if single else " single-zh"))
    with pytest.raises(ValueError, match="Inconsistent Mandarin"):
        bench._release(app, base, "zh", False, False)
    with ZipFile(app, "w") as z:
        z.writestr(marker, b"")
        z.writestr("experiments/asr/kaldi_decode.py", b"different")
    with pytest.raises(ValueError, match="Wrong package"):
        bench._release(app, base, "zh", False, False)
    ready.write_text(f"{small_run._key(app)} {flags}\n")
    with pytest.raises(ValueError, match="Different decoder source"):
        bench._release(app, base, "zh", False, False)


def test_package_binds_expanded_language_tables_and_non_kaldi_code(tmp_path):
    from zipfile import ZipFile

    from experiments.asr import small_assets, small_run

    app, work = tmp_path / "release.pyz", tmp_path / "work"
    base = work / "kaldi"
    base.mkdir(parents=True)
    (base / "G.carpa").write_bytes(b"model")
    for changed in (False, True):
        with ZipFile(app, "w") as z:
            for f in ("small_assets.py", "small_adapt.py"):
                source = (bench.HERE / f).read_bytes()
                if changed and f == "small_adapt.py":
                    source += b"# local edit"
                z.writestr("experiments/asr/" + f, source)
        flags = [small_run._key(app), "en"]
        stamp, _ = small_assets.inspect(work, flags)
        marker = work / ".ready"
        marker.write_text(" ".join([*flags, stamp]))
        if changed:
            with pytest.raises(ValueError, match="Different decoder source"):
                bench._release(app, base, "en", False, False)
            continue
        _, metadata = bench._release(app, base, "en", False, False)
        assert metadata["cache_bytes"] == marker.stat().st_size + 5
        assert metadata["cache_sha256"] == stamp.split("=")[1]
        marker.write_text(" ".join(flags))
        with pytest.raises(ValueError, match="fingerprint"):
            bench._release(app, base, "en", False, False)
        marker.write_text(" ".join([*flags, stamp]))
        (base / "G.carpa").write_bytes(b"other")
        with pytest.raises(ValueError, match="changed"):
            bench._release(app, base, "en", False, False)


def test_shared_independent_features_do_not_share_model_search(tmp_path, monkeypatch):
    from experiments.asr import kaldi_independent

    base, lang, split, work = setup(tmp_path, "en", monkeypatch)
    cache = tmp_path / "features"
    shutil.copytree(bench.BASE / lang / "data" / split, cache)
    with pytest.raises(ValueError, match="requires --per-wav"):
        bench.recognize(base, lang, split, work, nj=1, stage="decode", feature_cache=cache)

    def reuse(data, target, config, *, reuse, **kwargs):
        assert reuse and target.samefile(cache)
        return cache

    calls = []
    monkeypatch.setattr(kaldi_independent, "prepare", reuse)
    monkeypatch.setattr(kaldi_independent, "verify", lambda p: calls.append(p))
    for target in (work, tmp_path / "new"):
        bench.recognize(
            base, lang, split, target, nj=1, stage="decode", per_wav=True, feature_cache=cache
        )
        assert (target / "per-wav").samefile(cache)
        # Each new model must run its own SI and SAT searches.
        assert not (target / "primary/exp/sat/decode_direct_confirm.si").is_symlink()
        (base / bench.PRIMARY[lang] / "exp/sat/final.alimdl").write_text("new alignment")
    assert calls == [cache, cache]
    with pytest.raises(ValueError, match="Wrong independent"):
        bench.recognize(
            base, lang, split, work, nj=1, stage="score", per_wav=True, feature_cache=tmp_path
        )
