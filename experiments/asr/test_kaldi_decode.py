"""Synthetic Kaldi recipes. No speech data, graphs or Kaldi installation required."""

import gzip
import subprocess

import pytest

from experiments.asr.kaldi_decode import decode


@pytest.fixture
def recipe(tmp_path):
    # The three filters pass synthetic word IDs through and record their arguments.
    (tmp_path / "path.sh").write_text(
        """
export LOCAL_KALDI=ready
lattice-scale() { echo "$*" > scale; cat; }
lattice-add-penalty() { echo "$*" > penalty; cat; }
lattice-best-path() { echo "$*" > best; cat; }
"""
    )
    out = tmp_path / "exp/tri1/decode_tg_dev"
    out.mkdir(parents=True)
    (out / "num_jobs").write_text("2\n")
    for i, row in enumerate((b"abc 14 7\n", b"def\n", b"stale 9\n"), 1):
        (out / f"lat.{i}.gz").write_bytes(gzip.compress(row))
    return tmp_path, out


@pytest.mark.parametrize("sat", [False, True])
def test_recipe_and_reuse(recipe, sat, capfd):
    root, out = recipe
    script = root / "steps" / ("decode_fmllr.sh" if sat else "decode.sh")
    script.parent.mkdir()
    script.write_text(
        '#!/bin/bash\necho progress\n[[ "$LOCAL_KALDI" == ready ]] && echo "$*" > options\n'
    )
    script.chmod(0o755)
    args = root, "tri1", "tg", "dev"
    target = decode(*args, sat=sat, nj=2)
    captured = capfd.readouterr()
    assert captured.out == "" and "progress" in captured.err
    assert (root / "options").read_text().strip() == (
        "--skip-scoring true --cmd run.pl --nj 2 --beam 13 --lattice-beam 7 "
        "exp/tri1/graph_tg data/dev exp/tri1/decode_tg_dev"
    )
    assert target == out / "hyp.txt"
    assert target.read_bytes() == b"abc 14 7\ndef\n"
    assert (root / "best").read_text().strip() == "ark:- ark,t:-"
    script.rename(script.with_suffix(".unused"))
    assert decode(*args, reuse=True, lmwt=8.5, wip=-1.25) == target
    assert (root / "scale").read_text().strip() == "--inv-acoustic-scale=8.5 ark:- ark:-"
    assert (root / "penalty").read_text().strip() == "--word-ins-penalty=-1.25 ark:- ark:-"
    assert target.read_bytes() == b"abc 14 7\ndef\n"


def test_bad_shard_never_publishes_partial_ids(recipe):
    root, out = recipe
    (out / "hyp.txt").write_text("old\n")
    (out / "lat.2.gz").write_bytes(b"not gzip")
    with pytest.raises(subprocess.CalledProcessError):
        decode(root, "tri1", "tg", "dev", reuse=True)
    assert (out / "hyp.txt").read_text() == "old\n"


@pytest.mark.parametrize("invalid", [{"lmwt": 0}, {"nj": 0}, {"wip": float("nan")}])
def test_reject_invalid_settings(tmp_path, invalid):
    with pytest.raises(ValueError):
        decode(tmp_path, "tri1", "tg", "dev", **invalid)


def test_reject_unsafe_recipe_paths(tmp_path):
    with pytest.raises(ValueError):
        decode(tmp_path, "../model", "tg", "dev")


def test_two_stage_speaker_threshold_is_local(recipe):
    root, _ = recipe
    script = root / "steps/decode_fmllr.sh"
    script.parent.mkdir()
    line = "echo --fmllr-update-type=$fmllr_update_type >> options\n"
    script.write_text(line)
    args = root, "tri1", "tg", "dev"
    with pytest.raises(ValueError, match="both"):
        decode(*args, sat=True, min_count=400)
    script.write_text(line * 2)
    decode(*args, sat=True, nj=2, min_count=400)
    assert (root / "options").read_text().count("--fmllr-min-count=400") == 2
    assert script.read_text() == line * 2
    for options in ({"min_count": 0}, {"min_count": "400"}, {"min_count": 400, "reuse": True}):
        with pytest.raises(ValueError, match="frame count"):
            decode(*args, sat=True, **options)


def test_mmi_only_replaces_final_acoustics(recipe):
    root, _ = recipe
    script = root / "steps/decode_fmllr.sh"
    script.parent.mkdir()
    script.write_text('#!/bin/bash\necho "$*" > options\n')
    script.chmod(0o755)
    args = root, "tri1", "tg", "dev"
    with pytest.raises(ValueError, match="new SAT"):
        decode(*args, mmi=True)
    with pytest.raises(ValueError, match="new SAT"):
        decode(*args, mmi=True, sat=True, reuse=True)
    decode(*args, mmi=True, sat=True, nj=2)
    options = (root / "options").read_text()
    assert "--final-model exp/mmi/final.mdl" in options
    assert "--adapt-model" not in options and "--alignment-model" not in options


@pytest.mark.parametrize("refine", (True, False))
def test_reestimate_speaker_from_saved_first_pass(recipe, monkeypatch, refine):
    from experiments.asr import small_adapt

    root, _ = recipe
    script = root / "steps/decode_fmllr.sh"
    script.parent.mkdir()
    script.write_text("original")

    def speaker_recipe(src, *, repeat):
        assert src == "original" and repeat is refine
        return 'echo "$*" > options'

    monkeypatch.setattr(small_adapt, "recipe", speaker_recipe)
    args = root, "tri1", "tg", "dev"
    with pytest.raises(FileNotFoundError, match="speaker basis"):
        decode(*args, sat=True, basis=True)
    basis = root / "exp/tri1/graph_tg/basis.mat"
    basis.parent.mkdir()
    basis.touch()
    if refine:
        basis.with_name("refine").touch()
    decode(*args, sat=True, nj=2, basis=True, first_pass=True)
    assert "--si-dir exp/tri1/decode_tg_dev.si" in (root / "options").read_text()
    assert script.read_text() == "original"
    with pytest.raises(ValueError, match="new SAT"):
        decode(*args, first_pass=True)
    with pytest.raises(ValueError, match="frame count"):
        decode(*args, sat=True, basis=True, min_count=20)
