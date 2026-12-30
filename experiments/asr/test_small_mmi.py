"""Exercise the compact boosted-MMI boundary without a Kaldi installation."""

import gzip
import hashlib
import shutil

import pytest

from experiments.asr import small_mmi as mmi
from experiments.asr.test_small_acoustic import _model


def test_narrow_search_retains_updates_and_isolation():
    original = mmi.SCRIPT.read_text()
    narrow = mmi.recipe(original)
    assert "--beam 8 --lattice-beam 4 --max-active 1250" in narrow
    assert "--boost 0.05 --num-iters 4" in narrow
    assert "cp -RL data/lang" in narrow
    assert "cmp train.sha256" in narrow
    with pytest.raises(ValueError, match="Unexpected"):
        mmi.recipe(narrow)
    mandarin = mmi.recipe(original, "zh")
    assert "--beam 7 --lattice-beam 3 --max-active 950" in mandarin
    assert "--boost 0.05 --num-iters 4" in mandarin
    assert mmi.recipe(original, updates=8) == narrow.replace("--num-iters 4", "--num-iters 8")
    with pytest.raises(ValueError, match="updates"):
        mmi.recipe(original, updates=0)


def test_clean460_mmi_uses_its_own_graph_and_exact_transcripts(tmp_path, monkeypatch):
    from experiments.asr import kaldi_clean_fit as clean

    root = tmp_path / clean.WORK
    sat = root / "exp/sat"
    sat.mkdir(parents=True)
    for file in (root / "train.sha256", sat / ".complete"):
        file.write_text(clean.COMBINED + "\n")
    data = b"utt-1 hello world\n"
    monkeypatch.setattr(clean, "TRAIN_TEXT", hashlib.sha256(data).hexdigest())
    for path in ["data/train", "exp/mmi/train"]:
        train = root / path
        train.mkdir(parents=True)
        (train / "text").write_bytes(data)
    assert mmi._training_roots(tmp_path, "en", True) == (root, sat, sat)
    assert mmi._training_roots(tmp_path, "en", False)[2] == tmp_path / mmi.GRAPH
    work = tmp_path / "trial"
    with pytest.raises(ValueError, match="direct decoding graph"):
        mmi.prepare(tmp_path, work, clean460=True)
    (sat / "graph_direct").mkdir()
    (sat / "graph_direct/HCLG.fst").touch()
    with pytest.raises(ValueError, match="direct decoding graph"):
        mmi.prepare(tmp_path, work, clean460=True)
    assert not work.exists()
    with pytest.raises(ValueError, match="English"):
        mmi._training_roots(tmp_path, "zh", True)
    mmi._check_train(root, "en")
    (train / "text").write_bytes(b"utt-1 changed\n")
    with pytest.raises(ValueError, match="clean-460"):
        mmi._check_train(root, "en")
    (root / "exp/mmi").rename(root / "exp/smbr")
    (root / "exp/mmi").symlink_to("smbr")
    (root / "train").symlink_to("data/train")
    mmi._check_train(root, "en")
    (root / "train/text").write_bytes(b"utt-1 changed\n")
    with pytest.raises(ValueError, match="clean-460"):
        mmi._check_train(root, "en")


def test_preflight_checks_each_utterance_and_frame(tmp_path, monkeypatch):
    subset = tmp_path / "data/train/split1/1"
    subset.mkdir(parents=True)
    sat = tmp_path / "exp/sat"
    sat.mkdir(parents=True)
    (sat / "num_jobs").write_text("1\n")
    (sat / "trans.1").write_bytes(b"transform")
    (sat / "ali.1.gz").write_bytes(gzip.compress(b"a 1 2 3\nb 4 5\n"))
    archive = tmp_path / "data.ark"
    archive.write_bytes(b"data")
    for name in ("feats.scp", "cmvn.scp"):
        (subset / name).write_text(f"a {archive}:1\nb {archive}:3\n")
    for name in ("text", "utt2spk", "spk2utt"):
        (subset / name).write_text("a a\nb b\n")
    for file in subset.iterdir():
        shutil.copy(file, tmp_path / "data/train" / file.name)

    def read(args, *, input=None):
        if args[0].name == "feat-to-len":
            return b"a 3\nb 2\n"
        if args[0].name == "copy-matrix":
            return b"a [ 1 0 ]\nb [ 1 0 ]\n"
        assert args[0].name == "copy-int-vector"
        return input

    monkeypatch.setattr(mmi.subprocess, "check_output", read)
    assert mmi._check_alignments(tmp_path, tmp_path) == (1, 2, 5)
    for name in ("feats.scp", "cmvn.scp", "utt2spk", "spk2utt", "text"):
        path = subset / name
        contents = path.read_text()
        left, right = (row.split()[1] for row in contents.splitlines())
        path.write_text(f"a {right}\nb {left}\n")
        with pytest.raises(ValueError, match="shard"):
            mmi._check_alignments(tmp_path, tmp_path)
        path.write_text(contents)
    with monkeypatch.context() as edits:
        edits.setattr(mmi.subprocess, "check_output", lambda *_: b"a [ 1 0 ]\nc [ 1 0 ]\n")
        with pytest.raises(ValueError, match="Mismatched speaker transforms"):
            mmi._check_alignments(tmp_path, tmp_path)
    (sat / "ali.1.gz").write_bytes(gzip.compress(b"a 1 2\nb 3 4 5\n"))
    with pytest.raises(ValueError, match="Alignment mismatch"):
        mmi._check_alignments(tmp_path, tmp_path)
    (sat / "ali.1.gz").write_bytes(gzip.compress(b"a 1 2 3\n"))
    assert mmi._check_alignments(tmp_path, tmp_path, missing={b"b": 2}) == (1, 1, 3)
    with pytest.raises(ValueError, match="SAT exclusion"):
        mmi._check_alignments(tmp_path, tmp_path, missing={b"b": 4})
    with pytest.raises(ValueError, match="Alignment mismatch"):
        mmi._check_alignments(tmp_path, tmp_path, missing={b"a": 3})
    with pytest.raises(ValueError, match="Alignment mismatch"):
        mmi._check_alignments(tmp_path, tmp_path)


def test_private_train_filter_preserves_speaker_jobs_and_parent(tmp_path):
    source, data = tmp_path / "sat", tmp_path / "private"
    for folder, keys in (
        (source, "abcd"),
        (source / "split2/1", "ab"),
        (source / "split2/2", "cd"),
    ):
        folder.mkdir(parents=True)
        for name in ("text", "feats.scp", "utt2dur", "utt2spk", "wav.scp"):
            (folder / name).write_text("".join(f"{k} value\n" for k in keys))
        (folder / "spk2utt").write_text(
            ("S1 a b\n" if "a" in keys else "") + ("S2 c d\n" if "c" in keys else "")
        )
        (folder / "cmvn.scp").write_text("unchanged\n")
    shutil.copytree(source, data)
    expected = b"a value\nd value\n"
    digest = mmi._filter_train(data, 2, {b"b", b"c"})
    assert digest == hashlib.sha256(expected).hexdigest()
    assert (data / "text.sha256").read_text() == digest + "\n"
    assert (data / "text").read_bytes() == expected
    assert (data / "spk2utt").read_text() == "S1 a\nS2 d\n"
    assert (data / "split2/1/feats.scp").read_text() == "a value\n"
    assert (data / "split2/2/utt2spk").read_text() == "d value\n"
    assert (data / "split2/2/spk2utt").read_text() == "S2 d\n"
    assert (data / "cmvn.scp").read_text() == "unchanged\n"
    assert (source / "split2/1/text").read_text() == "a value\nb value\n"
    with pytest.raises(ValueError, match="entire speaker"):
        mmi._filter_train(data, 2, {b"a"})


@pytest.fixture
def training(tmp_path, monkeypatch):
    sat = tmp_path / "exp/sat"
    sat.mkdir(parents=True)
    for name in (".complete", "tree", "final.mat", "cmvn_opts", "splice_opts"):
        (sat / name).write_text(name)
    (sat / "final.alimdl").write_bytes(_model(-0.13))
    (sat / "final.mdl").write_bytes(_model(0.1))
    model = tmp_path / "exp/mmi"
    shutil.copytree(sat, model)
    (model / "final.mdl").write_bytes(_model(0.2).replace(b"test", b"rounded"))

    def convert(args, *, check):
        assert args[0].name == "gmm-copy" and args[1] == "--binary=true" and check
        shutil.copyfile(args[-2], args[-1])

    monkeypatch.setattr(mmi.subprocess, "check_output", lambda args: b"same")
    monkeypatch.setattr(mmi.subprocess, "run", convert)
    return sat, model


def test_export_keeps_original_transition_bytes_and_only_updates_gmm(tmp_path, training):
    sat, _ = training
    data = mmi.export(tmp_path, tmp_path)
    assert mmi.packed(tmp_path, sat) == data
    exported = tmp_path / "export/exp/sat"
    assert (exported / "final.mdl").read_bytes() == _model(0.2)
    assert (sat / "final.mdl").read_bytes() == _model(0.1)
    assert (exported / "final.alimdl").read_bytes() == _model(-0.13)
    with pytest.raises(FileExistsError):
        mmi.export(tmp_path, tmp_path)
    (sat / "final.alimdl").write_bytes(_model(0.3))
    with pytest.raises(ValueError, match="alignment"):
        mmi.packed(tmp_path, sat)


@pytest.mark.parametrize("legacy", [False, True])
def test_float_model_consumer_detects_changes_below_sat1_precision(tmp_path, training, legacy):
    sat, _ = training
    payload = mmi.export(tmp_path, tmp_path)
    if legacy:
        (tmp_path / "export/model.sha256").unlink()
    assert mmi.packed(tmp_path, sat, raw_base=tmp_path) == payload
    target = tmp_path / "export/exp/sat"
    original = (target / "final.mdl").read_bytes()
    changed = _model(0.2000002)
    assert original != changed
    (target / "final.mdl").write_bytes(changed)
    assert mmi.small_acoustic.pack(target) == payload
    with pytest.raises(ValueError, match="full-precision"):
        mmi.packed(tmp_path, sat, raw_base=tmp_path)


def test_different_transitions_or_tree_never_export(tmp_path, training, monkeypatch):
    sat, model = training
    monkeypatch.setattr(mmi.subprocess, "check_output", lambda args: args[2].read_bytes())
    with pytest.raises(ValueError, match="transitions"):
        mmi.export(tmp_path, tmp_path)
    (model / "tree").write_bytes(b"different")
    with pytest.raises(ValueError, match="tree"):
        mmi.export(tmp_path, tmp_path)
    assert not (tmp_path / "en.sat").exists()
    assert (sat / "tree").read_bytes() == b"tree"


def test_mandarin_export_requires_matching_filtered_training_data(tmp_path, training, monkeypatch):
    sat, model = training
    data = tmp_path / "data/train"
    data.mkdir(parents=True)
    (model / "train").mkdir()
    text = "S0001-000000 甲 乙\n"
    digest = hashlib.sha256(text.encode()).hexdigest()
    monkeypatch.setattr(mmi, "ZH_ALIGNED", digest)
    (data / "text.sha256").write_text(digest + "\n")
    (data / "text").write_text(text)
    (model / "train/text").write_text("different\n")
    with pytest.raises(ValueError, match="--lang zh"):
        mmi.export(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="partition"):
        mmi.export(tmp_path, tmp_path, lang="zh")
    (model / "train/text").write_text(text)
    payload = mmi.export(tmp_path, tmp_path, lang="zh")
    assert (tmp_path / "zh.sat").read_bytes() == payload
    assert mmi.packed(tmp_path, sat, lang="zh") == payload
    assert not (tmp_path / "en.sat").exists()
