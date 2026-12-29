"""Independent synthetic lattices, with an optional real Kaldi integration test."""

import gzip
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from experiments.asr.kaldi_mbr import decode, main


@pytest.fixture
def recipe(tmp_path):
    root = tmp_path / "recipe with spaces"
    out = root / "exp/tri3/decode_tg_dev"
    out.mkdir(parents=True)
    (out / "num_jobs").write_text("2\n")
    (root / "path.sh").write_text(
        """
echo "environment ready"
lattice-scale() { echo "$*" > scale; cat; }
lattice-add-penalty() { echo "$*" > penalty; cat; }
lattice-mbr-decode() { echo "$*" > mbr; cat; }
"""
    )
    for i, data in enumerate((b"alpha 10 11\n", b"beta\n", b"stale 9\n"), 1):
        (out / f"lat.{i}.gz").write_bytes(gzip.compress(data))
    return root, out


def test_temperature_scales_both_costs_and_uses_only_current_jobs(recipe):
    root, out = recipe
    (out / "hyp.txt").write_text("untouched\n")
    target = decode(out, lmwt=8.5, wip=-1.25, temperature=2)
    assert target == out / "hyp_mbr.txt"
    assert target.read_text() == "alpha 10 11\nbeta\n"
    assert (out / "hyp.txt").read_text() == "untouched\n"
    assert (root / "scale").read_text().strip() == "--inv-acoustic-scale=8.5 ark:- ark:-"
    assert (root / "penalty").read_text().strip() == "--word-ins-penalty=-1.25 ark:- ark:-"
    assert (root / "mbr").read_text().strip() == (
        "--lm-scale=0.5 --acoustic-scale=0.5 ark:- ark,t:-"
    )


def test_cli_with_explicit_root(recipe, capsys):
    root, out = recipe
    main([str(out.relative_to(root)), "--root", str(root), "--temperature", "0.5"])
    assert capsys.readouterr().out.strip() == str(out / "hyp_mbr.txt")
    assert "--lm-scale=2.0 --acoustic-scale=2.0" in (root / "mbr").read_text()


@pytest.mark.parametrize("field", ["lmwt", "temperature", "wip"])
def test_invalid_scales(tmp_path, field):
    for value in [float("inf"), float("nan")] + ([] if field == "wip" else [0, -1]):
        with pytest.raises(ValueError):
            decode(tmp_path, **{field: value})


def test_job_failure_does_not_publish_partial_output(recipe):
    _, out = recipe
    target = out / "hyp_mbr.txt"
    target.write_text("previous\n")
    (out / "lat.2.gz").write_bytes(b"broken")
    with pytest.raises(subprocess.CalledProcessError):
        decode(out)
    assert target.read_text() == "previous\n"
    (out / "num_jobs").write_text("0")
    with pytest.raises(ValueError, match="jobs"):
        decode(out)


def test_native_mbr_on_competing_paths(recipe):
    root, out = recipe
    tools = Path(__file__).resolve().parents[2] / ".cache/kaldi/env/bin"
    if not (tools / "lattice-mbr-decode").is_file():
        binary = shutil.which("lattice-mbr-decode")
        if binary is None:
            pytest.skip("Kaldi is optional")
        tools = Path(binary).parent
    (root / "path.sh").write_text(f'export PATH={shlex.quote(str(tools))}:"$PATH"\n')
    # A single path for 11 beats either path for 22, but the two paths
    # for 22 have more combined posterior mass at temperature 2.
    (out / "lat.1.gz").write_bytes(
        gzip.compress(b"mass \n0 1 11 0,0,1\n0 1 22 1,0,2\n0 1 22 1,0,3\n1 0,0,\n\n")
    )
    # Independently test LM/acoustic tradeoff and the cost of an extra word.
    (out / "lat.2.gz").write_bytes(
        gzip.compress(
            b"acoustic \n0 1 31 0,8,1\n0 1 32 1,0,2\n1 0,0,\n\n"
            b"length \n0 1 41 0,0,1\n1 2 42 0,0,2\n0 2 41 1,0,1_2\n2 0,0,\n\n"
        )
    )

    def ids(**options):
        return [line.split() for line in decode(out, **options).read_text().splitlines()]

    assert ids() == [["mass", "11"], ["acoustic", "31"], ["length", "41", "42"]]
    assert ids(temperature=2) == [["mass", "22"], ["acoustic", "31"], ["length", "41", "42"]]
    assert ids(lmwt=4, wip=2) == [["mass", "11"], ["acoustic", "32"], ["length", "41"]]
