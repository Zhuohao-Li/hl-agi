import lzma
import os
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import pytest

from experiments.asr import kaldi_setup, small_bundle, small_recipes, small_run

RUN = Path("egs/wsj/s5/utils/run.pl")


def _source(tmp_path):
    source = tmp_path / "upstream"
    for name in small_recipes.FILES:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path == source / RUN:
            path.symlink_to("parallel/run.pl")
            path = path.parent / "parallel/run.pl"
            path.parent.mkdir()
        path.write_text(name)
        path.chmod(0o755)
    return source


def test_application_shares_script_storage_and_restores_exact_executables(tmp_path, monkeypatch):
    assets, work, app = tmp_path / "assets", tmp_path / "work", tmp_path / "asr.pyz"
    small_recipes.pack(_source(tmp_path), assets / "recipes")
    small_bundle._write(app, assets)
    with ZipFile(app) as archive:
        assert archive.getinfo(small_recipes.BLOCK).compress_type == ZIP_STORED
        assert archive.read("recipes/COPYING") == b"COPYING"
        assert archive.read("recipes/egs/aishell/s5/conf/pitch.conf").endswith(b"pitch.conf")
        assert "experiments/asr/small_recipes.py" in archive.namelist()
        assert not set(small_recipes.SCRIPTS).intersection(archive.namelist())

    monkeypatch.setattr(small_run, "_graph", lambda *args: None)
    from experiments.asr import small_en

    monkeypatch.setattr(small_en, "unpack", lambda *args: None)
    small_run.prepare(app, work, ["en"], None)
    assert not (work / small_recipes.BLOCK).exists()
    for name in small_recipes.FILES:
        assert (work / "recipes" / name).read_bytes() == (assets / "recipes" / name).read_bytes()
    assert all(os.access(work / name, os.X_OK) for name in small_recipes.SCRIPTS)


def test_script_archive_never_takes_destinations_from_its_payload(tmp_path):
    with pytest.raises(ValueError, match="Invalid WSJ"):
        small_recipes.restore(lzma.compress(b"missing\0scripts"), tmp_path / "copy")
    assert not (tmp_path / "copy").exists()
    small_recipes.pack(_source(tmp_path), tmp_path / "recipes")
    (tmp_path / "recipes" / RUN).write_bytes(b"x\0y")
    assert small_recipes.collect(tmp_path) is None
    (tmp_path / small_recipes.BLOCK).touch()
    with pytest.raises(ValueError, match="Reserved"):
        small_recipes.collect(tmp_path)


def test_recipe_subset_survives_removing_original_tree(tmp_path):
    source = _source(tmp_path)
    (source / "unrelated").touch()
    recipes = small_recipes.pack(source, tmp_path / "app/source")
    source.rename(tmp_path / "moved")
    assert not (recipes / "unrelated").exists()
    assert (recipes / "COPYING").is_file()
    assert not (recipes / RUN).is_symlink()
    assert (recipes / RUN).read_text() == str(RUN)
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("gmm-init-mono", "fstcompile", "gmm-est-fmllr"):
        (tools / name).touch(mode=0o755)
    for lang in ("zh", "en"):
        root = tmp_path / lang
        kaldi_setup.configure(root, lang, recipes, tools)
        assert (root / "conf/mfcc.conf").is_file()
        assert (root / "conf/pitch.conf").is_file() == (lang == "zh")
        for script in ("utils/mkgraph.sh", "utils/run.pl", "steps/decode_fmllr.sh"):
            assert os.access(root / script, os.X_OK)
    with pytest.raises(FileExistsError):
        small_recipes.pack(tmp_path / "moved", recipes)


def test_recipe_symlink_must_stay_in_source(tmp_path):
    source = _source(tmp_path)
    outside = tmp_path / "other"
    outside.touch()
    (source / RUN).unlink()
    (source / RUN).symlink_to(outside)
    with pytest.raises(ValueError, match="outside Kaldi"):
        small_recipes.pack(source, tmp_path / "output")
