"""Exercise the uncompressed package boundary without a Kaldi installation."""

import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pytest

from experiments.asr import kaldi_listen, small_bundle, small_run


def test_syntax_requires_lattice_calibration(tmp_path):
    with pytest.raises(ValueError, match="--calibrate-en"):
        small_bundle.build(tmp_path / "model.pyz", 48_000_000, english_syntax=True)
    with pytest.raises(ValueError, match="--english-syntax"):
        small_bundle.build(tmp_path / "model.pyz", 48_000_000, english_topic=tmp_path)
    with pytest.raises(ValueError, match="--english-topic"):
        small_bundle.build(tmp_path / "model.pyz", 48_000_000, english_previous=True)
    with pytest.raises(ValueError, match="--english-syntax"):
        small_bundle.build(tmp_path / "model.pyz", 48_000_000, english_margin=tmp_path)
    bad = tmp_path / "margin.bin"
    bad.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="word and gap"):
        small_bundle.build(
            tmp_path / "model.pyz", 48_000_000, english_margin=bad, english_syntax=True
        )
    with pytest.raises(ValueError, match="--syntax-hours"):
        small_bundle.build(tmp_path / "model.pyz", 48_000_000, syntax_hours=460)
    with pytest.raises(ValueError, match="100 or 460"):
        small_bundle.build(
            tmp_path / "model.pyz", 48_000_000, english_syntax=True, syntax_hours=200
        )


@pytest.mark.parametrize("clean460", [False, True])
def test_grammar_uses_selected_training_transcripts_only(tmp_path, monkeypatch, clean460):
    from experiments.asr import english_text, kaldi_clean_fit, kaldi_syntax_fit, small_lex

    graph = tmp_path / "graph"
    graph.mkdir()
    monkeypatch.setattr(small_bundle, "BASE", tmp_path)
    monkeypatch.setattr(small_lex, "_extension", lambda *args: ({"sample": 0},))
    monkeypatch.setattr(english_text, "sentences", lambda: ["original transcripts"])

    def larger(root):
        assert root == tmp_path / kaldi_clean_fit.WORK
        return iter(["more training words"])

    def build(archive, wordfile, texts, *, temp_dir):
        assert wordfile.read_text() == "sample 0\n"
        return " ".join(texts).encode()

    monkeypatch.setattr(kaldi_clean_fit, "transcripts", larger)
    monkeypatch.setattr(kaldi_syntax_fit, "build", build)
    small_bundle._pack_syntax(graph, tmp_path / "labels", clean460=clean460)
    expected = b"more training words" if clean460 else b"original transcripts"
    assert (graph / "syntax.bin").read_bytes() == expected

    from experiments.asr import kaldi_topic_fit

    def tables(source, wordfile, *, temp_dir, syntax):
        assert source == tmp_path and syntax == expected
        assert wordfile.read_text() == "sample 0\n"
        return b"profiles", b"word order"

    monkeypatch.setattr(kaldi_topic_fit, "tables", tables)
    small_bundle._pack_syntax(
        graph, tmp_path / "labels", clean460=clean460, topic=tmp_path, previous=True
    )
    assert (graph / "topic.bin").read_bytes() == b"profiles"
    assert (graph / "previous.bin").read_bytes() == b"word order"


@pytest.mark.parametrize("option", ["word_pairs", "english_syntax"])
def test_training_tables_check_the_archive_before_packing(tmp_path, monkeypatch, option):
    from experiments.asr import kaldi_full

    archive = tmp_path / "4-gram.arpa.gz"
    archive.write_bytes(b"wrong source")
    monkeypatch.setattr(kaldi_full, "FOURGRAM", archive)
    with pytest.raises(ValueError, match="checksum"):
        small_bundle.build(
            tmp_path / "model.pyz",
            48_000_000,
            lexicon=tmp_path / "lexicon",
            calibration="fast",
            **{option: True},
        )


def test_stricter_limits_include_all_bytes_and_preserve_last_build(tmp_path, monkeypatch):
    from experiments.asr import small_en, small_graph, small_zh

    def skip(*args, **kwargs):
        pass

    app = tmp_path / "small.pyz"
    monkeypatch.setattr(
        small_bundle.small_recipes, "pack", lambda src, dest: dest.mkdir(parents=True)
    )
    for module in (small_en, small_zh, small_graph):
        monkeypatch.setattr(module, "pack", skip)
    monkeypatch.setattr(small_bundle.small_acoustic, "pack", lambda *_: b"model")
    monkeypatch.setattr(small_bundle, "_pack_speaker", skip)
    for limit in (0, -5, True, 1.25, small_run.LIMIT + 1):
        with pytest.raises(ValueError, match="max-bytes"):
            small_bundle.build(app, 1, max_bytes=limit)
    size = small_bundle.build(app, 1, max_bytes=10_000_000).total()
    assert app.stat().st_size == size
    app.write_bytes(b"last working recognizer")
    with pytest.raises(ValueError, match=f"below {size}"):
        small_bundle.build(app, 1, max_bytes=size)
    assert app.read_bytes() == b"last working recognizer"
    assert small_bundle.build(app, 1, max_bytes=size + 1).total() == size


def test_atomic_rebuild_cannot_relabel_prepared_assets(tmp_path, monkeypatch):
    from experiments.asr import small_en

    app, new, work = (tmp_path / n for n in ("recognizer.pyz", "new.pyz", "work"))
    for path, version in ((app, b"old"), (new, b"new")):
        with ZipFile(path, "w") as archive:
            archive.writestr("en_graph/version", version)
    original = small_run._key(app)

    def replace_while_building(name, work, seeds, bin_dir):
        assert (seeds / "en_graph/version").read_bytes() == b"old"
        new.replace(app)

    monkeypatch.setattr(small_run, "_graph", replace_while_building)
    monkeypatch.setattr(small_en, "unpack", lambda *_: None)
    small_run.prepare(app, work, ["en"], tmp_path)
    key, lang, fingerprint = (work / ".ready").read_text().split()
    assert [key, lang] == [original, "en"] and fingerprint.startswith("assets=")
    with pytest.raises(ValueError, match="Wrong package"):
        small_run.listen(app, work, "en", [])


def _assets(path):
    for name in (
        "recipes/egs/wsj/s5/utils/mkgraph.sh",
        "recipes/egs/librispeech/s5/conf/mfcc.conf",
        "acoustic/en.sat",
        "acoustic/zh.sat",
        "acoustic/zh.basis",
        "acoustic/tree.basis",
        "acoustic/tree.sat",
        "zh_graph/graph.xz",
        "en_graph/graph.xz",
        "zh_lm/table",
        "en_lm/table",
    ):
        target = path / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(name.encode())
    return path


def test_account_for_all_assets_and_zip_headers(tmp_path, monkeypatch):
    assets = _assets(tmp_path / "assets")
    app = tmp_path / "small app.pyz"
    counts = small_bundle._write(app, assets)
    original = app.read_bytes()
    assert counts.total() == len(original)
    assert counts["acoustic"] == sum(f.stat().st_size for f in (assets / "acoustic").iterdir())
    assert counts["container"] > 0 and counts["python"] > 0
    with ZipFile(app) as z:
        assert all(i.compress_type == ZIP_STORED for i in z.infolist())
        for item in z.namelist():
            if item.startswith("experiments/asr/") and not item.endswith("__init__.py"):
                assert (
                    z.read(item) == (small_bundle.kaldi_pack.SOURCE / Path(item).name).read_bytes()
                )
    small_bundle._write(app, assets)
    assert app.read_bytes() == original
    monkeypatch.setattr(small_run, "LIMIT", len(original))
    with pytest.raises(ValueError, match="below"):
        small_bundle._write(app, assets)
    monkeypatch.setattr(small_run, "LIMIT", len(original) + 1)
    assert small_run.sizes(app) == counts
    with ZipFile(app, "w", ZIP_DEFLATED) as z:
        z.writestr("asset", b"x" * 200)
    with pytest.raises(ValueError, match="outer compression"):
        small_run.sizes(app)


def test_isolated_info_and_bad_wav_without_original_repo(tmp_path):
    app = tmp_path / "recognizer.pyz"
    counts = small_bundle._write(app, _assets(tmp_path / "assets"))
    cmd = [sys.executable, "-I", app]
    assert subprocess.check_output([*cmd, "info"], cwd=tmp_path, text=True).endswith(
        f"total {counts.total()}\n"
    )
    bad = tmp_path / "invalid.wav"
    bad.write_bytes(b"garbage")
    result = subprocess.run(
        [*cmd, "listen", "en", bad], check=False, cwd=tmp_path, text=True, capture_output=True
    )
    assert result.returncode and "WAV" in result.stderr and "ModuleNotFound" not in result.stderr


@pytest.mark.parametrize("single", [False, True])
def test_build_chinese_graphs_from_one_seed(tmp_path, monkeypatch, capfd, single):
    from experiments.asr import small_assets, small_en, small_graph, small_zh

    app = tmp_path / "small.pyz"
    assets = _assets(tmp_path / "assets")
    if single:
        (assets / "zh_graph/single").touch()
        small_bundle._write(app, assets)
        with pytest.raises(ValueError, match="Conflicting"):
            small_run.prepare(app, tmp_path / "bad", ["zh"], tmp_path)
        (assets / "acoustic/tree.basis").unlink()
        (assets / "acoustic/tree.sat").unlink()
    small_bundle._write(app, assets)
    workspace = tmp_path / "work"
    seen = []
    shared = workspace / "kaldi/context/zh/data/lang_dense"

    def expand(source, root, bin_dir, *, compile_graph):
        assert not compile_graph and not shared.exists()
        assert (source / "graph.xz").is_file() and root / "data/lang_dense" == shared
        (shared / "phones").mkdir(parents=True)
        (shared / "phones/disambig.int").write_bytes(b"42")
        (shared / "G.fst").write_bytes(b"grammar")
        return shared

    def graph(name, work, seeds, bin_dir):
        assert not (seeds / "en_graph").exists()
        assert not (seeds / "acoustic/en.sat").exists()
        assert os.access(work / "recipes/egs/wsj/s5/utils/mkgraph.sh", os.X_OK)
        assert (seeds / "zh_graph/graph.xz").exists()
        assert (seeds / f"acoustic/{name}.sat").exists()
        assert (seeds / f"acoustic/{name}.basis").exists()
        folder = work / "kaldi" / small_run.ROOTS[name] / "data/lang_dense"
        for path in ("G.fst", "phones/disambig.int"):
            assert (folder / path).samefile(shared / path)
        seen.append(name)

    def lm(source, root, bin_dir):
        assert seen == (["zh"] if single else ["zh", "tree"])
        assert root == workspace / "kaldi/context/zh"
        assert (source / "table").read_bytes() == b"zh_lm/table"
        assert not (source.parent / "en_lm").exists()

    monkeypatch.setattr(small_graph, "unpack", expand)
    monkeypatch.setattr(small_run, "_graph", graph)
    monkeypatch.setattr(small_zh, "unpack", lm)
    monkeypatch.setattr(small_en, "unpack", lambda *args: pytest.fail("unexpected English LM"))
    small_run.prepare(app, workspace, ["zh"], tmp_path)
    assert {p.name for p in workspace.iterdir()} == {"recipes", "kaldi", ".ready"}
    assert (workspace / "kaldi/tree").exists() != single
    _, sizes = small_assets.verify(workspace, small_run._key(app))
    assert sizes["other"] == (
        sum(p.stat().st_size for p in (workspace / "recipes").rglob("*") if p.is_file())
        + len(b"42grammar")
        + (workspace / ".ready").stat().st_size
    )
    with pytest.raises(FileExistsError):
        small_run.prepare(app, workspace, ["zh"], tmp_path)

    def wav(lang, file, *, base, lm, system):
        expected = "charlm" if single else "blend"
        assert (lang, base, lm, system) == ("zh", workspace / "kaldi", expected, "context")
        os.write(1, b"Kaldi diagnostic\n")
        return file.stem

    monkeypatch.setattr(kaldi_listen, "transcribe", wav)
    small_run.listen(app, workspace, "zh", [Path("one.wav"), Path("two.wav")])
    assert capfd.readouterr().out == "one\ntwo\n"
    with pytest.raises(ValueError, match="Wrong package"):
        small_run.listen(app, workspace, "en", [])
    app.write_bytes(b"different")
    with pytest.raises(ValueError, match="Wrong package"):
        small_run.listen(app, workspace, "zh", [])


def test_failing_recipe_replays_diagnostics(capfd):
    with pytest.raises(ValueError, match="failed"), kaldi_listen.diagnostics():
        os.write(2, b"missing graph input\n")
        raise ValueError("failed")
    assert "missing graph input" in capfd.readouterr().err


def test_speaker_basis_comes_from_matching_training_run(tmp_path, monkeypatch):
    from experiments.asr import small_adapt

    monkeypatch.setattr(small_bundle, "BASE", tmp_path)
    origin = tmp_path / "deep/en/exp/sat"
    expanded = tmp_path / small_run.ROOTS["en"] / "exp/sat"
    for sat in (origin, expanded):
        sat.mkdir(parents=True)
        (sat / ".complete").write_text("training digest")
    monkeypatch.setattr(small_adapt, "pack", lambda sat: (sat / "trans.1").read_bytes())
    (origin / "trans.1").write_bytes(b"adapt")
    assets = _assets(tmp_path / "assets")
    small_bundle._pack_speaker(assets, "en")
    assert (assets / "acoustic/en.basis").read_bytes() == b"adapt"
    (origin / ".complete").write_text("other training set")
    with pytest.raises(ValueError, match="Training transforms"):
        small_bundle._pack_speaker(assets, "en")

    from experiments.asr import kaldi_clean_fit

    root = tmp_path / kaldi_clean_fit.WORK
    clean = root / "exp/sat"
    clean.mkdir(parents=True)
    for path in (clean / ".complete", root / "train.sha256"):
        path.write_text(kaldi_clean_fit.COMBINED + "\n")
    lang = root / "data/lang"
    deploy = tmp_path / small_run.ROOTS["en"] / "data/lang_books"
    for folder in (lang, deploy):
        folder.mkdir(parents=True)
        (folder / "topo").write_text("topology")
        (folder / "phones.txt").write_text("a 1\n")
    (clean / "phones.txt").write_text("a 1\n")
    (deploy / "phones.txt").write_text("a 1\n#0 2\n")
    (clean / "trans.1").write_bytes(b"new speakers")
    small_bundle._pack_speaker(assets, "en", clean460=True)
    assert (assets / "acoustic/en.basis").read_bytes() == b"new speakers"
    from experiments.asr import kaldi_basis_fit

    monkeypatch.setattr(
        kaldi_basis_fit, "pack", lambda sat: b"scaled " + (sat / "trans.1").read_bytes()
    )
    small_bundle._pack_speaker(assets, "en", clean460=True, english_curvature=True)
    assert (assets / "acoustic/en.basis").read_bytes() == b"scaled new speakers"
    with pytest.raises(ValueError, match="speaker bases"):
        small_bundle.build(tmp_path / "invalid", 1, adapted=False, english_curvature=True)
    (deploy / "topo").write_text("different")
    with pytest.raises(ValueError, match="topology"):
        small_bundle._sat_paths("en", True)
    (clean / "phones.txt").write_text("a 2\n")
    with pytest.raises(ValueError, match="Training phone IDs"):
        small_bundle._sat_paths("en", True)


def test_optional_english_extension_precedes_graph_compilation(tmp_path, monkeypatch):
    from experiments.asr import (
        kaldi_setup,
        small_acoustic,
        small_adapt,
        small_en,
        small_graph,
        small_lex,
    )

    assets = _assets(tmp_path / "assets")
    (assets / "en_graph" / small_lex.NAME).write_bytes(b"new words")
    (assets / "en_graph/calibrate").write_text("fast\n")
    (assets / "en_graph/previous.bin").write_bytes(b"previous")
    assert "kaldi_margin" not in small_bundle._runtime_modules(assets)
    (assets / "en_graph/syntax.bin").write_bytes(b"syntax")
    (assets / "en_graph/margin.bin").write_bytes(b"odds")
    assert {"kaldi_margin", "kaldi_syntax"} <= set(small_bundle._runtime_modules(assets))
    basis = bytes(range(80)) * (40 * 41)
    (assets / "acoustic/en.basis").write_bytes(basis)
    app = tmp_path / "extended.pyz"
    small_bundle._write(app, assets)
    with ZipFile(app) as archive:
        assert len(archive.read("acoustic/en.basis")) < len(basis)
    workspace = tmp_path / "expanded"
    root = workspace / "kaldi" / small_run.ROOTS["en"]
    events = []

    def grammar(source, target, bin_dir, *, compile_graph):
        assert source.name == "en_graph" and target == root and not compile_graph
        events.append("grammar")
        return root / "data/lang_books"

    def extend(source, target, *, bin_dir):
        assert bin_dir == tmp_path
        assert (source / small_lex.NAME).read_bytes() == b"new words" and target == root
        (target / "data/lang_fourgram").mkdir(parents=True)
        events.append("extend")

    def compile(target, lang_dir):
        assert target == root and lang_dir == root / "data/lang_books"
        events.append("compile")

    monkeypatch.setattr(kaldi_setup, "configure", lambda *args, inference: None)
    monkeypatch.setattr(small_acoustic, "unpack", lambda *args: events.append("sat"))
    monkeypatch.setattr(small_graph, "unpack", grammar)
    monkeypatch.setattr(small_en, "unpack", lambda *args: events.append("lm"))
    monkeypatch.setattr(small_lex, "unpack", extend)
    monkeypatch.setattr(small_graph, "mkgraph", compile)

    def restore_basis(raw, path):
        assert raw == basis
        events.append("basis")

    monkeypatch.setattr(small_adapt, "unpack", restore_basis)
    small_run.prepare(app, workspace, ["en"], tmp_path)
    assert events == ["sat", "grammar", "lm", "extend", "compile", "basis"]
    assert (root / "data/lang_fourgram/calibrate").read_text() == "fast\n"
    assert (root / "data/lang_fourgram/previous.bin").read_bytes() == b"previous"
    assert (root / "data/lang_fourgram/margin.bin").read_bytes() == b"odds"
    with pytest.raises(ValueError, match="calibration"):
        small_bundle.build(app, 1000, calibration="single")
    with pytest.raises(ValueError, match="calibration"):
        small_bundle.build(app, 1000, calibration="fast", lexicon=tmp_path, adapted=False)


@pytest.mark.parametrize("languages", [("en",), ("zh",), ("en", "zh")])
def test_mmi_only_replaces_requested_main_model(tmp_path, monkeypatch, languages):
    from experiments.asr import small_en, small_graph, small_mmi, small_zh

    def skip(*args, **kwargs):
        pass

    reads = []

    def packed(work, sat, lang, *, raw_base=None):
        if raw_base is not None:
            reads.append((lang, raw_base))
        assert work == tmp_path / lang
        assert sat == small_bundle.BASE / small_run.ROOTS[lang] / "exp/sat"
        return lang.encode()

    monkeypatch.setattr(
        small_bundle.small_recipes, "pack", lambda src, dest: dest.mkdir(parents=True)
    )
    monkeypatch.setattr(small_bundle.small_acoustic, "pack", lambda sat: b"original")
    monkeypatch.setattr(small_bundle, "_pack_speaker", skip)
    for module in (small_en, small_zh, small_graph):
        monkeypatch.setattr(module, "pack", skip)
    monkeypatch.setattr(small_mmi, "packed", packed)
    app = tmp_path / "mmi.pyz"
    fits = {lang: tmp_path / lang for lang in languages}
    small_bundle.build(app, 100, mmi=fits.get("en"), mmi_zh=fits.get("zh"))
    with ZipFile(app) as z:
        for name in small_run.ROOTS:
            expected = name.encode() if name in languages else b"original"
            assert z.read(f"acoustic/{name}.sat") == expected
        assert all("mmi" not in path for path in z.namelist())

    def relative(sat, step, alignment_step, *, weight_bits):
        original = small_bundle.BASE / small_run.ROOTS["en"] / "exp/sat"
        assert sat == (tmp_path / "en/export/exp/sat" if "en" in languages else original)
        assert (step, alignment_step) == (24, 40 if weight_bits else 48)
        assert weight_bits in (None, 15)
        return b"relative"

    monkeypatch.setattr(small_bundle.small_acoustic, "pack_relative", relative)
    small_bundle.build(app, 1000, english_step=24, mmi=fits.get("en"), mmi_zh=fits.get("zh"))
    assert reads == ([("en", small_bundle.BASE)] if "en" in languages else [])
    with ZipFile(app) as z:
        assert z.read("acoustic/en.sat") == b"relative"
        assert z.read("acoustic/zh.sat") == (b"zh" if "zh" in languages else b"original")
        assert z.read("acoustic/tree.sat") == b"original"
    small_bundle.build(
        app, 1000, english_step=24, english_si_step=40, english_weight_bits=15, mmi=fits.get("en")
    )
    with pytest.raises(ValueError, match="require --english-step"):
        small_bundle.build(app, 1000, english_si_step=40)
    with pytest.raises(ValueError, match="SI step"):
        small_bundle.build(app, 1000, english_step=24, english_si_step=0)
    with pytest.raises(ValueError, match="probability grid"):
        small_bundle.build(app, 1000, english_step=24, english_weight_bits=8)
    with pytest.raises(ValueError, match="step"):
        small_bundle.build(app, 1000, english_step=251)


def test_mandarin_refinement_applies_to_both_chinese_bases_only(tmp_path, monkeypatch):
    from experiments.asr import kaldi_setup, small_acoustic, small_adapt, small_graph, small_zh

    app = tmp_path / "small.pyz"
    with pytest.raises(ValueError, match="speaker bases"):
        small_bundle.build(app, 100, adapted=False, refine_zh=True)
    seeds = _assets(tmp_path / "assets")
    (seeds / "zh_graph/refine").touch()
    small_bundle._write(app, seeds)
    work = tmp_path / "work"

    def write_basis(data, path):
        path.write_bytes(data)

    def grammar(source, root, bin_dir, *, compile_graph):
        assert not compile_graph
        path = root / "data/lang_dense"
        path.mkdir(parents=True)
        (path / "G.fst").write_bytes(b"grammar")
        return path

    def mkgraph(root, folder):
        assert folder == root / "data/lang_dense"
        assert (folder / "G.fst").read_bytes() == b"grammar"
        target = root / "exp/sat/graph_direct"
        target.mkdir(parents=True)
        (target / "HCLG.fst").write_text(root.parent.name)
        return target

    monkeypatch.setattr(kaldi_setup, "configure", lambda *args, inference: None)
    for module in (small_acoustic, small_zh):
        monkeypatch.setattr(module, "unpack", lambda *args: None)
    monkeypatch.setattr(small_graph, "unpack", grammar)
    monkeypatch.setattr(small_graph, "mkgraph", mkgraph)
    monkeypatch.setattr(small_adapt, "unpack", write_basis)
    small_run.prepare(app, work, ["zh"], tmp_path, jobs=2)
    for name in ("zh", "tree"):
        graph = work / "kaldi" / small_run.ROOTS[name] / "exp/sat/graph_direct"
        assert (graph / "refine").is_file() and (graph / "basis.mat").is_file()
        assert (graph / "HCLG.fst").read_text() == ("context" if name == "zh" else "tree")


def test_extra_word_context_requires_expanded_english_lexicon(tmp_path):
    with pytest.raises(ValueError, match="requires --lexicon"):
        small_bundle.build(tmp_path / "bad.pyz", 100, word_pairs=True)
    with pytest.raises(ValueError, match="requires --lexicon"):
        small_bundle.build(tmp_path / "bad.pyz", 100, extended_pairs=True)


def test_compact_app_only_includes_context_decoder():
    assert "small_extended" in small_bundle.MODULES
    assert "small_extended_build" not in small_bundle.MODULES
    assert not any(name.endswith("_fit") for name in small_bundle.MODULES)


def test_mandarin_grid_uses_original_tree_and_verified_context_export(tmp_path, monkeypatch):
    from experiments.asr import small_en, small_graph, small_mmi, small_zh

    monkeypatch.setattr(small_bundle, "BASE", tmp_path)
    monkeypatch.setattr(
        small_bundle.small_recipes, "pack", lambda src, dest: dest.mkdir(parents=True)
    )
    for module in (small_en, small_zh, small_graph):
        monkeypatch.setattr(module, "pack", lambda *a, **kw: None)
    monkeypatch.setattr(small_bundle.small_acoustic, "pack", lambda sat: b"original")
    fit = tmp_path / "mmi"
    reads = []

    def validate(work, sat, *, lang, raw_base):
        assert sat == tmp_path / "context/zh/exp/sat"
        reads.append((lang, work, raw_base))

    def relative(sat, step, si_step, *, weight_bits):
        assert (step, si_step, weight_bits) == (24, 40, 15)
        return sat.relative_to(tmp_path).as_posix().encode()

    monkeypatch.setattr(small_mmi, "packed", validate)
    monkeypatch.setattr(small_bundle.small_acoustic, "pack_relative", relative)
    app = tmp_path / "model.pyz"
    small_bundle.build(
        app,
        100,
        adapted=False,
        mmi_zh=fit,
        mandarin_step=24,
        mandarin_si_step=40,
        mandarin_weight_bits=15,
    )
    assert reads == [("zh", fit, tmp_path)]
    with ZipFile(app) as archive:
        assert archive.read("acoustic/en.sat") == b"original"
        assert archive.read("acoustic/zh.sat") == b"mmi/export/exp/sat"
        assert archive.read("acoustic/tree.sat") == b"tree/zh/exp/sat"

    with pytest.raises(ValueError, match="require --mandarin-step"):
        small_bundle.build(app, 100, english_step=24, mandarin_si_step=40)
    with pytest.raises(ValueError, match="mandarin quantization step"):
        small_bundle.build(app, 100, mandarin_step=True)

    monkeypatch.setattr(small_graph, "pack", lambda root, graph: graph.mkdir())
    small_bundle.build(app, 100, adapted=False, single_zh=True)
    with ZipFile(app) as archive:
        assert "zh_graph/single" in archive.namelist()
        assert "acoustic/zh.sat" in archive.namelist()
        assert not any(name.startswith("acoustic/tree.") for name in archive.namelist())
