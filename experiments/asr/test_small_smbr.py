"""Exercise state-risk safeguards without Kaldi or speech data."""

import pytest

from experiments.asr import small_smbr as smbr

UPSTREAM = "smooth_to_mode=true\ngmm-est-weights-ebw - raw\n"


def test_recipe_fixes_both_upstream_smoothing_options():
    text = smbr.recipe(UPSTREAM)
    assert text == "smooth_to_model=true\ngmm-est-weights-ebw --weight-tau=$weight_tau - raw\n"
    for bad in (text, UPSTREAM * 2, "smooth_to_mode=true"):
        with pytest.raises(ValueError, match="recipe"):
            smbr.recipe(bad)


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _log(path, text):
    _write(path, text + "\n# Ended (code 0) at noon\n")


def _fixture(root, nj):
    train, out, den = root / "train", root / "exp/smbr", root / "den"
    for path in (out, den, root / "exp/sat"):
        _write(path / "num_jobs", str(nj))
    all_rows = ""
    for j in range(1, nj + 1):
        missed = j == nj
        rows = f"u{j} dummy\n" + ("lost dummy\n" if missed else "")
        all_rows += rows
        _write(train / f"split{nj}/{j}/feats.scp", rows)
        detail = "Not producing output for utterance lost since no final-state\n" if missed else ""
        _log(
            den / f"log/decode_den.{j}.log",
            f"Log-like per frame for utterance u{j} is -3.0 over 23 frames.\n"
            + detail
            + f"Done 1 utterances, failed for {int(missed)}",
        )
        _log(
            out / f"log/acc.0.{j}.log",
            "# lattice-to-smbr-post --acoustic-scale=0.08 --one-silence-class=true\n"
            "lattice-to-smbr-post Done 1 lattices.\n"
            "Done 1 lattices with errors on 0, #frames is 23\n"
            f"Done 1 files, {int(missed)} had errors.",
        )
    for name in ("text", "feats.scp"):
        _write(train / name, all_rows)
    _log(
        out / "log/update.0.log",
        "# --smooth-from-model=true --tau=1600 --weight-tau=160\nWritten model to exp/smbr/1.mdl",
    )
    _write(out / "1.mdl", "GMM")
    (out / "final.mdl").symlink_to("1.mdl")
    return out


@pytest.mark.parametrize("nj", [9, 11])
def test_distinguish_failed_search_from_missing_frames(tmp_path, nj):
    out = _fixture(tmp_path, nj)
    assert smbr.audit(tmp_path) == {
        "jobs": nj,
        "aligned": nj + 1,
        "used": nj,
        "frames": 23 * nj,
        "failed": ["lost"],
        "updates": 1,
    }
    path = out / f"log/acc.0.{nj}.log"
    path.write_text(path.read_text().replace("1 had errors", "0 had errors"))
    with pytest.raises(ValueError, match="had errors"):
        smbr.audit(tmp_path)


@pytest.mark.parametrize(
    "file, old, new",
    [
        ("log/update.0.log", "weight-tau=160", "weight-tau=1600"),
        ("log/acc.0.1.log", "23", "22"),
        ("log/acc.0.1.log", "Done 1 lattices.", "Done 0 lattices."),
        ("log/acc.0.1.log", "code 0", "code 1"),
        ("log/acc.0.1.log", "class=true", "class=false"),
        ("num_jobs", "2", "3"),
    ],
)
def test_audit_rejects_setting_or_coverage_drift(tmp_path, file, old, new):
    path = _fixture(tmp_path, 2) / file
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        smbr.audit(tmp_path)


def test_never_write_to_source(tmp_path):
    with pytest.raises(ValueError, match="fresh sMBR"):
        smbr.prepare(tmp_path, tmp_path, tmp_path / "oops")
    with pytest.raises(ValueError, match="parallel"):
        smbr.fit(tmp_path, tmp_path, tmp_path, 0)


def test_reject_changed_training_text_before_state_risk_update(tmp_path):
    from experiments.asr import kaldi_clean_fit

    source = tmp_path / "boost"
    work = tmp_path / "risk"
    _write(source / "exp/sat/.complete", kaldi_clean_fit.COMBINED)
    _write(source / "data/train/text", "u1 changed\n")
    with pytest.raises(ValueError, match="clean-460"):
        smbr.prepare(tmp_path, source, work)
    assert not work.exists()
