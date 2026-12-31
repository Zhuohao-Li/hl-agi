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


def _search_shards(root, nj=2, *, omitted=()):
    lengths = {f"u{j}": j + 10 for j in range(1, nj + 1)}
    lengths["old"] = 25
    _write(root / "den/num_jobs", str(nj))
    for j in range(1, nj + 1):
        subset = f"split{nj}/{j}"
        keys = [f"u{j}"] + (["old"] if j == nj else [])
        _write(root / f"train/{subset}/feats.scp", "".join(f"{k} feat\n" for k in keys))
        _write(root / f"den/lat.{j}.gz", "lattice")
        command = (
            "# gmm-latgen-faster --beam=10 --lattice-beam=6 --acoustic-scale=0.08 "
            f"--max-active=2500 exp/sat/final.mdl den/dengraph/HCLG.fst ark:exp/sat/trans.{j} "
            f"scp:train/{subset}/feats.scp"
        )
        rows = [
            f"Not producing output for utterance {k} since no final-state"
            if k in omitted
            else f"Log-like per frame for utterance {k} is -4 over {lengths[k]} frames."
            for k in keys
        ]
        bad = len(set(keys).intersection(omitted))
        _log(
            root / f"den/log/decode_den.{j}.log",
            "\n".join([command, *rows, f"Done {len(keys) - bad} utterances, failed for {bad}"]),
        )
    before = {
        "jobs": nj,
        "aligned": nj + 1,
        "used": nj,
        "frames": sum(lengths.values()) - 25,
        "failed": ["old"],
        "updates": 4,
    }
    return root / "den", root / "train", before, lengths


@pytest.mark.parametrize("nj, omit", [(9, ()), (11, ("old",))])
def test_refresh_recovers_only_previously_failed_training_paths(tmp_path, nj, omit):
    den, train, before, lengths = _search_shards(tmp_path, nj, omitted=omit)
    counts, recovered = smbr._refreshed_counts(den, train, before, lengths)
    assert counts["used"] == nj + int(not omit)
    assert counts["frames"] == before["frames"] + (0 if omit else 25)
    assert counts["failed"] == list(omit)
    assert recovered == ([] if omit else ["old"])


def test_refresh_rejects_new_search_loss_even_when_total_coverage_is_unchanged(tmp_path):
    args = _search_shards(tmp_path, omitted={"u2"})
    with pytest.raises(ValueError, match="lost training"):
        smbr._refreshed_counts(*args)


@pytest.mark.parametrize(
    "old, new",
    [
        ("--beam=10", "--beam=8"),
        ("--lattice-beam=6", "--lattice-beam=5"),
        ("--acoustic-scale=0.08", "--acoustic-scale=0.1"),
        ("--max-active=2500", "--max-active=1250"),
        ("exp/sat/final.mdl", "other.mdl"),
        ("trans.2", "trans.1"),
        ("dengraph/HCLG.fst", "graph_direct/HCLG.fst"),
        ("split2/2", "split2/1"),
        ("over 12 frames", "over 13 frames"),
        ("code 0", "code 1"),
    ],
)
def test_refresh_rejects_input_or_frame_drift(tmp_path, old, new):
    args = _search_shards(tmp_path)
    path = tmp_path / "den/log/decode_den.2.log"
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        smbr._refreshed_counts(*args)


def test_refresh_rejects_other_gmm_or_transcript(tmp_path, monkeypatch):
    from experiments.asr import kaldi_clean_fit as clean

    source, work = tmp_path / "boost", tmp_path / "risk"
    _write(source / "exp/sat/.complete", clean.COMBINED)
    for root in [source / "data/train", work / "train"]:
        for folder in [root, root / "split1/1"]:
            for name in ("text", "feats.scp", "utt2spk", "cmvn.scp", "spk2utt"):
                _write(folder / name, "utt train\n")
    with pytest.raises(ValueError, match="partition"):
        smbr._refresh_inputs(tmp_path, source, work, 1)
    monkeypatch.setattr(clean, "TRAIN_TEXT", smbr.hashlib.sha256(b"utt train\n").hexdigest())
    _write(work / "exp/sat/final.mdl", "changed")
    monkeypatch.setattr(smbr.small_mmi, "_binary", lambda *args: b"model")
    with pytest.raises(ValueError, match="full-precision"):
        smbr._refresh_inputs(tmp_path, source, work, 1)
    _write(work / "train/split1/1/feats.scp", "utt test\n")
    with pytest.raises(ValueError, match="training input"):
        smbr._refresh_inputs(tmp_path, source, work, 1)


def test_refresh_reuses_graph_and_records_recovery(tmp_path, monkeypatch):
    import json

    source, work = tmp_path / "boost", tmp_path / "risk"
    old = source / "exp/mmi/den"
    for name in ["dengraph/HCLG.fst", "lang/G.fst", "lang/words.txt", "lang/phones.txt"]:
        _write(old / name, name)
    _write(work / "exp/sat/final.mdl", "bMMI4")
    _write(work / "train/text", "u train\n")
    den, _, before, lengths = _search_shards(work, 11)
    monkeypatch.setattr(smbr, "_refresh_inputs", lambda *args: lengths)

    def run(args, *, cwd, check):
        assert cwd == work and check
        assert args[0] == "steps/make_denlats.sh"
        assert args[2] == "run.pl --max-jobs-run 2"
        assert args[3:5] == ["--nj", "11"]
        assert (den / "dengraph/HCLG.fst").read_text() == "dengraph/HCLG.fst"
        assert not (den / "dengraph/HCLG.fst").samefile(old / "dengraph/HCLG.fst")
        smbr.shutil.copytree(old / "lang", den / "lang")

    monkeypatch.setattr(smbr.subprocess, "run", run)
    result = smbr._refresh(tmp_path, source, work, 2, before)
    report = json.loads((den / "coverage.json").read_text())
    assert report["before"] == before and report["after"] == result
    assert report["recovered"] == {"old": 25}
    assert report["model_sha256"] == smbr.hashlib.sha256(b"bMMI4").hexdigest()


@pytest.mark.parametrize("refresh", [False, True])
def test_refresh_is_opt_in(monkeypatch, refresh):
    import sys

    argv = ["small_smbr", "source", "work"] + (["--refresh-denominator"] if refresh else [])

    def fake_fit(base, source, work, jobs, *, refresh_denominator):
        assert refresh_denominator is refresh
        return b"model"

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(smbr, "fit", fake_fit)
    smbr.main()
