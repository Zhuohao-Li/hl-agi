"""Audit synthetic, isolated Kaldi manifests. No real recordings or decoding."""

import shutil
import wave
from hashlib import sha256

import pytest

from experiments.asr import kaldi_data
from experiments.asr import kaldi_disjoint as check


def _wav(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes([value, 0]))
    return path


def _workspace(root, lang, rows):
    kaldi_data.write_rows(lang, root, "train", rows)
    train = root / "data/train"
    ids = check.kaldi_audit._table(train / "id_map.tsv")
    (train / "feats.scp").write_text("".join(f"{key} feature\n" for key in ids))
    stamp = "".join(f"{speaker}\t{key}\t{text}\n" for _, text, speaker, key in rows)
    digest = sha256(stamp.encode()).hexdigest() + "\n"
    (root / "train.sha256").write_text(digest)
    (root / "exp/sat").mkdir(parents=True)
    (root / "exp/sat/.complete").write_text(digest)


@pytest.fixture
def wide(tmp_path, monkeypatch):
    root = tmp_path / "wide/en"
    # The manifest and alphabetical speaker orders differ. One source row
    # is unused and can overlap the test, just as with vocabulary filtering.
    seed = [(_wav(tmp_path / "seed/a.wav", 1), "Yes!", "2", "2-8-1")]
    extra = [
        (_wav(tmp_path / "rest/b.wav", 2), "It's OK", "1", "1-7-2"),
        (_wav(tmp_path / "rest/c.wav", 3), "Go", "3", "3-7-3"),
    ]
    monkeypatch.setattr(check.libri_train, "CACHE", tmp_path / "seed")
    monkeypatch.setattr(check.libri_rest, "CACHE", tmp_path / "rest")
    monkeypatch.setattr(check.libri_train, "records", lambda: seed)
    monkeypatch.setattr(check.libri_rest, "records", lambda: extra)
    monkeypatch.setattr(check.libri_more, "records", lambda: pytest.fail("unused cache"))
    sample = [(_wav(tmp_path / "test.wav", 3), "", "en", "3-7-3")]
    monkeypatch.setattr(check.kaldi_official, "records", lambda lang: sample)
    _workspace(root, "en", seed + extra[:1])
    return root, sample


def test_audit_real_retained_rows_and_snapshot(wide):
    root, _ = wide
    train, official = check.audit(root, "en")
    assert train.counts() == (2, 2, 2)
    assert official.counts() == (1, 1, 1)
    assert train.overlap(official) == (0, 0, 0)
    copy = root.parent.parent / "deep/en"
    shutil.copytree(root, copy, ignore=shutil.ignore_patterns("id_map.tsv"))
    (copy / "source").write_text("wide")
    assert check.training(copy, "en") == train
    (copy / "data/train/utt2spk").write_text("wrong speaker\n")
    with pytest.raises(ValueError, match="Snapshot training data"):
        check.training(copy, "en")


@pytest.mark.parametrize(
    ("key", "pcm", "overlap"),
    [("2-8-1", 4, "(1, 0, 1)"), ("3-7-3", 1, "(0, 1, 0)"), ("1-9-0", 4, "(0, 0, 1)")],
)
def test_no_leak_by_id_pcm_or_natural_speaker(wide, key, pcm, overlap):
    root, sample = wide
    sample[0] = (_wav(sample[0][0], pcm), "", "en", key)
    with pytest.raises(ValueError, match="Official overlap") as exc:
        check.audit(root, "en")
    assert overlap in str(exc.value)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("text", "transcript keys"),
        ("feats.scp", "feature keys"),
        ("spk2utt", "speaker groups"),
        ("id_map.tsv", "training ID"),
        ("wav.scp", "outside the pinned"),
    ],
)
def test_partial_or_unverified_export_is_rejected(wide, name, message):
    root, _ = wide
    (root / "data/train" / name).write_text("u untrusted |\n")
    with pytest.raises(ValueError, match=message):
        check.training(root, "en")


def test_manifest_rebuilt_not_just_compared_to_completion_marker(wide):
    root, _ = wide
    (root / "train.sha256").write_text("a" * 64)
    with pytest.raises(ValueError, match="Model and training"):
        check.training(root, "en")
    (root / "exp/sat/.complete").write_text("a" * 64)
    with pytest.raises(ValueError, match="verified sources"):
        check.training(root, "en")


@pytest.mark.parametrize(("system", "prefix"), [("wide", 8), ("corpus", 35)])
def test_aishell_uses_the_required_pinned_prefix(system, prefix, tmp_path, monkeypatch):
    root = tmp_path / system / "zh"
    cache = tmp_path / "aishell_rest"
    path = _wav(cache / f"shard-{prefix - 1:02d}/0/example.wav", 3)
    rows = [(path, "甲乙", "S0002", "BAC009S0002W0001")]
    _workspace(root, "zh", rows)
    calls = []

    def load(n):
        calls.append(n)
        return rows

    monkeypatch.setattr(check.aishell_rest, "CACHE", cache)
    monkeypatch.setattr(check.aishell_rest, "records", load)
    assert check.training(root, "zh").counts() == (1, 1, 1)
    assert calls == [prefix]
