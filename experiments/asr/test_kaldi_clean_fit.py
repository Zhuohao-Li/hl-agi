import hashlib
import wave

import pytest

from experiments.asr import kaldi_clean_fit as fit


def test_clean_training_text_and_speaker_transform_origin(tmp_path, monkeypatch):
    root = tmp_path / fit.WORK
    train = root / "data/train"
    train.mkdir(parents=True)
    data = b"id-1 keep these words\nid-2 and these\n"
    (train / "text").write_bytes(data)
    with pytest.raises(ValueError, match="training text"):
        fit.transcripts(root)
    monkeypatch.setattr(fit, "TRAIN_TEXT", hashlib.sha256(data).hexdigest())
    assert list(fit.transcripts(root)) == ["keep these words", "and these"]
    sat = root / "exp/sat"
    sat.mkdir(parents=True)
    stamp = fit.COMBINED + "\n"
    (root / "train.sha256").write_text(stamp)
    (sat / ".complete").write_text("other model\n")
    with pytest.raises(ValueError, match="Incomplete"):
        fit.completed_sat(tmp_path)
    (sat / ".complete").write_text(stamp)
    assert fit.completed_sat(tmp_path) == sat


def test_recheck_seed_identity_text_and_samples(tmp_path, monkeypatch):
    audio = tmp_path / "clip.wav"
    data = tmp_path / "wide/en/data/train"
    data.mkdir(parents=True)
    with wave.open(str(audio), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(range(40)))
    digest = hashlib.sha256(bytes(range(40))).hexdigest()
    (data / "wav.scp").write_text(f"utt {audio}\n")
    (data / "text").write_text("utt the day\n")
    (data / "id_map.tsv").write_text("utt 10-222-0000\n")
    expected = hashlib.sha256(f"10-222-0000\t{digest}\tthe day\n".encode()).hexdigest()
    monkeypatch.setattr(fit, "SEED", expected)
    assert fit._seed(tmp_path) == ([(audio.resolve(), "the day", "10", "10-222-0000")], {digest})
    (data / "text").write_text("utt today\n")
    with pytest.raises(ValueError, match="Changed"):
        fit._seed(tmp_path)
    (data / "id_map.tsv").write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        fit._seed(tmp_path)


def test_manifest_includes_all_new_transcripts_and_rejects_copies(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.libri_360, "SHARDS", 2)
    for i in range(2):
        folder = tmp_path / f"{i:04}"
        folder.mkdir()
        path = folder / "manifest.tsv"
        path.write_text(f"15-202-{i:04}\tpcm{i}\t40\ta test\n")
    original = fit._manifest(tmp_path, set())
    with pytest.raises(ValueError, match="Repeated audio"):
        fit._manifest(tmp_path, {"pcm0"})
    path.write_text("15-202-0001\tpcm1\t40\tchanged\n")
    assert fit._manifest(tmp_path, set()) != original


@pytest.mark.parametrize("reader", ["460", "1"])
def test_reject_held_out_or_repeated_readers(reader):
    with pytest.raises(ValueError, match="speaker"):
        fit._check_partitions([(None, "one", "1", "x")], [(None, "two", reader, "y")])
