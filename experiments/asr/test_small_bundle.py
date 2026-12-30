"""Exercise the uncompressed package boundary without a Kaldi installation."""

import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pytest

from experiments.asr import kaldi_listen, small_bundle, small_run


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


def test_build_both_chinese_graphs_from_one_seed(tmp_path, monkeypatch, capfd):
    from experiments.asr import small_en, small_zh

    app = tmp_path / "small.pyz"
    small_bundle._write(app, _assets(tmp_path / "assets"))
    workspace = tmp_path / "work"
    seen = []

    def graph(name, work, seeds, bin_dir):
        assert not (seeds / "en_graph").exists()
        assert not (seeds / "acoustic/en.sat").exists()
        assert os.access(work / "recipes/egs/wsj/s5/utils/mkgraph.sh", os.X_OK)
        assert (seeds / "zh_graph/graph.xz").exists()
        assert (seeds / f"acoustic/{name}.sat").exists()
        assert (seeds / f"acoustic/{name}.basis").exists()
        seen.append(name)

    def lm(source, root, bin_dir):
        assert seen == ["zh", "tree"]
        assert root == workspace / "kaldi/context/zh"
        assert (source / "table").read_bytes() == b"zh_lm/table"
        assert not (source.parent / "en_lm").exists()

    monkeypatch.setattr(small_run, "_graph", graph)
    monkeypatch.setattr(small_zh, "unpack", lm)
    monkeypatch.setattr(small_en, "unpack", lambda *args: pytest.fail("unexpected English LM"))
    small_run.prepare(app, workspace, ["zh"], tmp_path)
    assert {p.name for p in workspace.iterdir()} == {"recipes", ".ready"}
    with pytest.raises(FileExistsError):
        small_run.prepare(app, workspace, ["zh"], tmp_path)

    def wav(lang, file, *, base, lm, system):
        assert (lang, base, lm, system) == ("zh", workspace / "kaldi", "blend", "context")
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
