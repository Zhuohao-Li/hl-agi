import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("kaldi_mmi.sh")


def write(path, contents="data\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)


def executable(path, body):
    write(path, "#!/usr/bin/env bash\nset -eu\n" + body)
    path.chmod(0o755)


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "scale/en"
    sat = root / "exp/sat"
    write(root / "path.sh", 'export PATH="$PWD/steps:$PATH"\n')
    write(root / "train.sha256")
    write(sat / ".complete")
    write(sat / "num_jobs", "2\n")
    for name in (
        "tree",
        "final.mat",
        "final.mdl",
        "final.alimdl",
        "phones.txt",
        "graph_direct/HCLG.fst",
    ):
        write(sat / name)
    for j in (1, 2):
        write(sat / f"ali.{j}.gz")
        write(sat / f"trans.{j}")
        write(root / f"data/train/split2/{j}/feats.scp")
    for name in ("text", "feats.scp", "cmvn.scp", "utt2spk", "spk2utt"):
        write(root / "data/train" / name)
    write(tmp_path / "seed/lang/G.fst")
    (root / "data/lang").symlink_to(tmp_path / "seed/lang")
    executable(
        root / "steps/make_denlats.sh",
        """
test "$1" = --cmd && test "$2" = "run.pl --max-jobs-run 1"
shift 2
test "$*" = "--nj 2 --num-threads 1 --transform-dir exp/sat --beam 10 --lattice-beam 5 --max-active 2500 exp/mmi/train exp/mmi/lang exp/sat exp/mmi/den"
echo modified > exp/mmi/lang/G.fst
echo modified > exp/mmi/train/split2/1/feats.scp
mkdir exp/mmi/den
echo lattice > exp/mmi/den/lat.1.gz
echo lattice > exp/mmi/den/lat.2.gz
""",
    )
    executable(
        root / "steps/train_mmi.sh",
        """
test "$1" = --cmd && test "$2" = "run.pl --max-jobs-run 1"
shift 2
test "$*" = "--boost 0.05 --num-iters 4 exp/mmi/train exp/mmi/lang exp/sat exp/mmi/den exp/mmi"
cp exp/sat/tree exp/sat/final.mat exp/mmi/
echo boosted > exp/mmi/final.mdl
""",
    )
    executable(root / "steps/copy-transition-model", 'test "$1" = --binary=false\necho t > "$3"\n')
    return root


def run(root, jobs="1"):
    return subprocess.run(["bash", SCRIPT, jobs], cwd=root, check=False, capture_output=True)


def test_isolated_mmi_keeps_sat_partitions_and_shared_graph(workspace):
    result = run(workspace)
    assert result.returncode == 0, result.stderr
    for item in ("data/lang/G.fst", "data/train/split2/1/feats.scp", "exp/sat/final.mdl"):
        assert (workspace / item).read_text() == "data\n"
    out = workspace / "exp/mmi"
    assert (out / "final.mdl").read_text() == "boosted\n"
    assert (out / ".complete").read_bytes() == (workspace / "train.sha256").read_bytes()
    assert (out / "graph_direct").resolve() == workspace / "exp/sat/graph_direct"
    assert run(workspace).returncode != 0


@pytest.mark.parametrize("name", ["exp/sat/ali.2.gz", "exp/sat/trans.1", "exp/sat/.complete"])
def test_reject_incomplete_or_unmatched_sat(workspace, name):
    write(workspace / name, "stale" if name.endswith(".complete") else "")
    assert run(workspace).returncode != 0
    assert not (workspace / "exp/mmi").exists()


def test_reject_invalid_concurrency(workspace):
    assert run(workspace, "0").returncode != 0
    assert not (workspace / "exp/mmi").exists()


def test_never_mark_incompatible_model_complete(workspace):
    executable(workspace / "steps/copy-transition-model", 'echo "$2" > "$3"\n')
    assert run(workspace).returncode != 0
    assert not (workspace / "exp/mmi/.complete").exists()
