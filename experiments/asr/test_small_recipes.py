import os
from pathlib import Path

import pytest

from experiments.asr import kaldi_setup, small_recipes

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
