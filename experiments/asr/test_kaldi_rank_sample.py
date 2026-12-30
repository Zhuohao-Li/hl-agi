import hashlib
import json
import shutil
import struct
import wave
from pathlib import Path

import pytest

from experiments.asr import kaldi_rank_sample as sample

SEED = "1-1-0000"
EXTRA = [f"2-2-{i:04}" for i in range(7)]
SETS = {"loo": [6, 4, 5, 2], "brief": [0, 1]}


def test_selection_uses_ids_then_disjoint_shortest_with_stable_ties():
    all_ids = [SEED, *EXTRA]
    picked = sample.select([SEED], all_ids[::-1])
    assert picked == [EXTRA[i] for i in SETS["loo"]]
    combined = dict(enumerate(all_ids))
    lengths = dict.fromkeys(combined, 20)
    assert sample.shortest([SEED], combined, picked, lengths) == [EXTRA[3], EXTRA[0]]
    with pytest.raises(ValueError, match="overlap"):
        sample.shortest([SEED], combined, [*picked, SEED], lengths)
    with pytest.raises(ValueError, match="inventory"):
        sample.shortest([SEED], combined, picked, {1: 20})
    with pytest.raises(ValueError, match="two additional"):
        sample.shortest([SEED], combined, [*picked, EXTRA[0], EXTRA[1]], lengths)


@pytest.mark.parametrize("bad", [EXTRA[1], "1-9-0000", "460-3-0001"])
def test_duplicate_recording_or_forbidden_reader(bad):
    with pytest.raises(ValueError, match="distinct|reader"):
        sample.select([SEED], [SEED, *EXTRA, bad])


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _mfcc(i):
    frames = 10 + i
    return b"\0BCM " + struct.pack("<ffii", 0, 1, frames, 13) + bytes(13 * (8 + frames))


def _stats(frames):
    return b"\0BDM " + struct.pack("<BiBi104xd112x", 4, 2, 4, 14, frames)


def _fake_cmvn(base, work, data):
    offsets = []
    with (work / "cmvn.ark").open("wb") as out:
        for utt, value in sample._table(data / "feats.scp").items():
            speaker = utt.split("-")[0]
            offset = int(value.split(":")[1])
            frames = struct.unpack_from("<i", (work / "feats.ark").read_bytes(), offset + 13)[0]
            out.write(speaker.encode() + b" ")
            offsets.append(f"{speaker} cmvn.ark:{out.tell()}\n")
            out.write(_stats(frames))
    (data / "cmvn.scp").write_text("".join(offsets))


def _expected(indices):
    artifacts = {name: b"" for name in sample.FILES["loo"]}
    for j, i in enumerate(indices):
        speaker = f"clip{j:04}"
        utt = f"{speaker}-{j:06}"
        artifacts["feats.ark"] += utt.encode() + b" " + _mfcc(i)
        artifacts["cmvn.ark"] += speaker.encode() + b" " + _stats(10 + i)
        artifacts["labels/text"] += f"{utt} number {i}\n".encode()
        artifacts["labels/id_map.tsv"] += f"{utt}\t{EXTRA[i]}\n".encode()
    return {name: _sha(blob) for name, blob in artifacts.items()}


@pytest.fixture
def training(tmp_path, monkeypatch):
    base, audio = tmp_path / "cache", tmp_path / "audio"
    root, shard = base / sample.fit.WORK, audio / "0000"
    data, ark = root / "data/train", root / "mfcc/raw_mfcc_train.1.ark"
    for folder in [data, ark.parent, shard]:
        folder.mkdir(parents=True)
    tables = {
        "id_map.tsv": f"1-000000\t{SEED}\n",
        "utt2spk": "1-000000 1\n",
        "text": "1-000000 old\n",
        "wav.scp": "1-000000 unused.wav\n",
        "feats.scp": "1-000000 unused.ark:1\n",
        "utt2num_frames": "1-000000 11\n",
    }
    manifest = ""
    with ark.open("wb") as out:
        for i, key in enumerate(EXTRA):
            utt, path = f"2-{i + 1:06}", shard / f"{key}.wav"
            n = 400 + (9 + i) * 160
            pcm = bytes([i]) * (2 * n)
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(pcm)
            manifest += f"{key}\t{_sha(pcm)}\t{n}\tnumber {i}\n"
            out.write(utt.encode() + b" ")
            tables["feats.scp"] += f"{utt} {ark}:{out.tell()}\n"
            out.write(_mfcc(i))
            tables["wav.scp"] += f"{utt} {path}\n"
            tables["id_map.tsv"] += f"{utt}\t{key}\n"
            tables["utt2spk"] += f"{utt} 2\n"
            tables["utt2num_frames"] += f"{utt} {10 + i}\n"
            tables["text"] += f"{utt} number {i}\n"
    for name, text in tables.items():
        (data / name).write_text(text)
    (shard / "manifest.tsv").write_text(manifest)
    monkeypatch.setattr(sample.libri_360, "SHARDS", 1)
    monkeypatch.setattr(sample.fit, "COMBINED", sample.fit._manifest(audio, set()))
    monkeypatch.setattr(sample.fit, "TRAIN_TEXT", _sha(tables["text"].encode()))
    (root / "train.sha256").write_text(sample.fit.COMBINED)
    for name in ("SEED_COUNT", "SEED_READERS", "READERS"):
        monkeypatch.setattr(sample, name, 1)
    monkeypatch.setattr(sample, "EXTRA_COUNT", len(EXTRA))
    monkeypatch.setattr(sample, "SEED_IDS", sample._digest([SEED]))
    for name, indices in SETS.items():
        digest = sample._digest([EXTRA[i] for i in indices])
        monkeypatch.setattr(sample, "BRIEF" if name == "brief" else "SELECTED", digest)
        monkeypatch.setitem(sample.FILES, name, _expected(indices))
    monkeypatch.setattr(sample, "_cmvn", _fake_cmvn)
    return base, audio, tmp_path / "sample"


@pytest.mark.parametrize("split", SETS)
def test_export_round_trip_and_key_mismatch(training, split):
    base, audio, target = training
    report = sample.prepare(base, audio, target, short=split == "brief")
    assert report == json.loads((target / "report.json").read_bytes())
    assert report["frames"] == sum(i + 10 for i in SETS[split])
    data = target / "data" / split
    assert {p.name for p in data.iterdir()} == {
        "utt2spk",
        "spk2utt",
        "wav.scp",
        "feats.scp",
        "cmvn.scp",
    }
    waves = sample._table(data / "wav.scp")
    words, ids = sample.references(target, reversed(waves))
    for utt, i in zip(waves, SETS[split], strict=True):
        assert words[utt] == ["number", str(i)]
        assert ids[utt] == EXTRA[i]
        assert not Path(waves[utt]).samefile(audio / "0000" / f"{ids[utt]}.wav")
    for invalid in [list(waves)[:1], [*waves][:-1] + ["other"], [next(iter(waves))] * len(waves)]:
        with pytest.raises(ValueError):
            sample.references(target, invalid)
    with pytest.raises(FileExistsError):
        sample.prepare(base, audio, target)
    with pytest.raises(ValueError, match="outside"):
        sample.prepare(base, audio, base / "bad")


def test_cross_set_aliases_and_stale_cache(training):
    base, audio, target = training
    short = target.with_name("brief")
    sample.prepare(base, audio, target)
    sample.prepare(base, audio, short, short=True)
    keys = sample._table(short / "data/brief/wav.scp")
    with pytest.raises(ValueError, match="Changed"):
        sample.references(target, keys)
    relocated = shutil.copytree(short, target.with_name("copy"))
    with pytest.raises(ValueError, match="index"):
        sample.references(relocated, keys)
    for name in (
        "data/brief/feats.scp",
        "data/brief/cmvn.scp",
        "labels/text",
        "labels/id_map.tsv",
        "feats.ark",
    ):
        path = short / name
        original = path.read_bytes()
        path.write_bytes(original[:-2] + b"X\n")
        with pytest.raises(ValueError, match="Changed"):
            sample.references(short, keys)
        path.write_bytes(original)


@pytest.mark.parametrize("bad", ["pcm", "offset", "reader"])
def test_corrupt_training_does_not_publish(training, bad):
    base, audio, target = training
    data = base / sample.fit.WORK / "data/train"
    if bad == "pcm":
        path = audio / "0000" / f"{EXTRA[0]}.wav"
        path.write_bytes(path.read_bytes()[:-1] + b"X")
    elif bad == "offset":
        path = data / "feats.scp"
        rows = sample._table(path)
        path.write_text(path.read_text().replace(rows["2-000001"], rows["2-000002"]))
    else:
        path = data / "utt2spk"
        path.write_text(path.read_text().replace("2-000001 2", "2-000001 3"))
    with pytest.raises(ValueError, match="WAV|offset|reader"):
        sample.prepare(base, audio, target, short=True)
    assert not target.exists()
