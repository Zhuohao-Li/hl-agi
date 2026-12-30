"""Check MMI coverage without a corpus, acoustic model or Kaldi install."""

import pytest

from experiments.asr.small_mmi_audit import audit


@pytest.fixture
def run(tmp_path):
    mmi = tmp_path / "exp/mmi"

    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        end = "# Ended (code 0) at noon\n" if path.suffix == ".log" else ""
        path.write_text(data + end)

    for path in ("num_jobs", "den/num_jobs"):
        write(mmi / path, "2\n")
    for path in (tmp_path / "data/train/feats.scp", mmi / "train/feats.scp", mmi / "train/text"):
        write(path, "a x\nb x\nc x\n")
    write(mmi / "train/split2/1/feats.scp", "a x\nb x\n")
    write(mmi / "train/split2/2/feats.scp", "c x\n")
    for j, key, frames, failures in ((1, "a", 21, 1), (2, "c", 34, 0)):
        skipped = "Not producing output for utterance b since no final-state reached.\n"
        write(
            mmi / f"den/log/decode_den.{j}.log",
            skipped * failures
            + f"Log-like per frame for utterance {key} is -5.2 over {frames} frames.\n"
            + f"Done 1 utterances, failed for {failures}\n",
        )
        for step in range(4):
            write(
                mmi / f"log/acc.{step}.{j}.log",
                f"Done 1 lattices with errors on 0, #frames is {frames}\n"
                f"Done 1 files, {failures} had errors.\n"
                "Done adding 1 posteriors;  0 with errors.\n",
            )
    for step in range(4):
        write(mmi / f"log/update.{step}.log", f"Written model to exp/mmi/{step + 1}.mdl\n")
    (mmi / "4.mdl").touch()
    (mmi / "final.mdl").symlink_to("4.mdl")
    return tmp_path


@pytest.mark.parametrize("count", (8, 12))
def test_longer_runs_require_all_logs_and_the_final_model(run, count):
    mmi = run / "exp/mmi"
    logs = mmi / "log"
    for step in range(4, count):
        for j in (1, 2):
            (logs / f"acc.{step}.{j}.log").write_bytes((logs / f"acc.0.{j}.log").read_bytes())
        (logs / f"update.{step}.log").write_text(
            (logs / "update.0.log").read_text().replace("1.mdl", f"{step + 1}.mdl")
        )
    (mmi / f"{count}.mdl").touch()
    with pytest.raises(ValueError, match="Final model"):
        audit(run, updates=count)
    (mmi / "final.mdl").unlink()
    (mmi / "final.mdl").symlink_to(f"{count}.mdl")
    assert audit(run, updates=count)["updates"] == count
    with pytest.raises(ValueError, match="update count"):
        audit(run)


def test_counts_each_aligned_clip_once_and_reports_explicit_failures(run):
    assert audit(run) == {
        "jobs": 2,
        "aligned": 3,
        "used": 2,
        "frames": 55,
        "failed": ["b"],
        "updates": 4,
    }


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("train/split2/2/feats.scp", "c x", "a x"),
        ("den/log/decode_den.1.log", "utterance b", "utterance a"),
        ("den/log/decode_den.1.log", "failed for 1", "failed for 0"),
        ("den/log/decode_den.2.log", "utterance c", "utterance d"),
        ("log/acc.0.1.log", "#frames is 21", "#frames is 22"),
        ("log/acc.1.1.log", "1 had errors", "0 had errors"),
        ("log/acc.2.2.log", "1 posteriors", "0 posteriors"),
        ("log/acc.3.2.log", "code 0", "code 2"),
        ("log/update.3.log", "4.mdl", "3.mdl"),
    ],
)
def test_changed_partition_dropped_frame_or_partial_update_fails(run, name, old, new):
    path = run / "exp/mmi" / name
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        audit(run)


def test_wrong_number_of_updates_fails(run):
    (run / "exp/mmi/log/update.4.log").touch()
    with pytest.raises(ValueError, match="update count"):
        audit(run)
