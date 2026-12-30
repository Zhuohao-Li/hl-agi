"""Sample train-clean-360 readers unseen by the 100h SAT fit.

Select four recordings per reader by ID, or two additional short ones with
--short. Both sets are part of 460h training and may occur in language model
text. Use these only for calibration with the 100h acoustic model.

From the repo root, write to a fresh output folder with
python -m experiments.asr.kaldi_rank_sample runs/hl6-train/audio runs/rank-sample
"""

import argparse
import hashlib
import json
import re
import shutil
import struct
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.asr import kaldi_audit, kaldi_setup, libri_360, sentences
from experiments.asr import kaldi_clean_fit as fit

TRAIN100 = "f1181ecf953f0535069bb968666ab27f1a5ac9c526aadd1dc5c9392888613945"
SEED_COUNT, SEED_READERS, EXTRA_COUNT, READERS = 28413, 250, 104014, 921
SEED_IDS = "342584edd0b8aac84372b85202bea8531f4904a8372b5585bf2f475f5cad315b"
SELECTED = "3f115f58db1a3ec399101e2605252ab79726cf714542601882a1467924200141"
BRIEF = "35353f8c99d170f379ea40fd8ae4ac323412d39dd7a659b7500ad61fb479793d"
# Bind the anonymous ordering to both features and labels. The two exports
# intentionally reuse the same anonymous names, so key membership alone is unsafe.
FILES = {
    "loo": {
        "feats.ark": "6feeaa97049edf6996dfb7dc0f77b1a3eafcb44895abcaf5f8258c3b892ca41c",
        "cmvn.ark": "5a75aecfd987d53d057831eb1bb3ea756d53496ee9d524611ac295d2a02d9c96",
        "labels/text": "f802171faa70d7a0855269e42ae90ef2de8eea1b1a813794241790a978c0240f",
        "labels/id_map.tsv": "b02169f25f8ad5402376f31d04ea0d3a12639fe0baee9a8d3dd5692f18dec8ba",
    },
    "brief": {
        "feats.ark": "60b585b9ca3a90594edc55c776b8faeb75df843d40db6f26be8a60e2812e05ed",
        "cmvn.ark": "46fdbe7f234c1b02e5057e8485defd271472cf6c6f63b09f075df4c80ff45ebf",
        "labels/text": "ff8fd84911cd904950b77c7cd3716c2b019d5af0e57f039679c43a7d6596358f",
        "labels/id_map.tsv": "5654a773e7c0446f2bf85ff216eb6d029f32ac03ba34e1af11be6d94f2b6eb84",
    },
}
_table = kaldi_audit._table


def _digest(keys):
    return hashlib.sha256("".join(k + "\n" for k in keys).encode()).hexdigest()


def _files(root, split):
    files = {}
    for name in FILES[split]:
        if (root / name).resolve() != root / name:
            raise ValueError("Expected private rank calibration files")
        with (root / name).open("rb") as stream:
            files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if files != FILES[split]:
        raise ValueError("Changed rank calibration features, labels or key assignment")
    return files


def select(seed, combined):
    """Rank by recording ID only. Neither text nor feature length is an input."""
    previous, records = set(seed), set(combined)
    if (
        not previous
        or len(previous) != len(seed)
        or len(records) != len(combined)
        or not previous < records
    ):
        raise ValueError("Expected distinct recording IDs and a strict seed subset")
    readers = {k.split("-")[0] for k in previous}
    groups = defaultdict(list)
    for key in records - previous:
        groups[key.split("-")[0]].append(key)
    if readers & groups.keys() or "460" in readers or "460" in groups:
        raise ValueError("Repeated or excluded reader")
    if any(len(g) < 4 for g in groups.values()):
        raise ValueError("Every new reader needs four recordings")

    def rank(key):
        return hashlib.sha256(b"hl-loo-en-v1\0" + key.encode()).digest(), key

    return sorted((k for g in groups.values() for k in sorted(g, key=rank)[:4]), key=rank)


def shortest(seed, combined, used, lengths):
    """Add two disjoint short clips per reader. Ties use a content-independent digest."""

    def rank(key):
        return hashlib.sha256(b"hl-short-en-v1\0" + key.encode()).digest(), key

    skip = set(seed) | set(used)
    groups = {k.split("-")[0]: [] for k in used}
    if len(skip) != len(seed) + len(used) or not skip < set(combined.values()):
        raise ValueError("Unexpected overlap or missing training sample")
    if lengths.keys() != combined.keys() or any(int(n) <= 0 for n in lengths.values()):
        raise ValueError("Mismatched training frame inventory")
    for utt, key in combined.items():
        if key not in skip:
            speaker = key.split("-")[0]
            if speaker not in groups:
                raise ValueError("Unexpected short clip or speaker")
            groups[speaker].append((int(lengths[utt]), rank(key), key))
    if any(len(g) < 2 for g in groups.values()):
        raise ValueError("Need two additional recordings per speaker")
    return sorted((k for g in groups.values() for _, _, k in sorted(g)[:2]), key=rank)


def _ids(root):
    folder = root / "data/train"
    ids, speakers = (_table(folder / name) for name in ("id_map.tsv", "utt2spk"))
    if ids.keys() != speakers.keys() or any(
        not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]{4}", k)
        or k.split("-")[0] != speakers[u]
        or not re.fullmatch(r"[0-9]+-[0-9]{6}", u)
        or u.split("-")[0] != speakers[u]
        for u, k in ids.items()
    ):
        raise ValueError("Incorrect training reader or recording key")
    return ids


def _selection(base, short):
    root = base / fit.WORK
    if (root / "train.sha256").read_text().strip() != fit.COMBINED:
        raise ValueError("Unexpected clean-460 training stamp")
    # kaldi_data.write_rows numbers the seed before the new recordings, then
    # sorts the keys. Check against the original 100h recording IDs independently.
    combined = _ids(root)
    seed = {u: k for u, k in combined.items() if int(u.split("-")[1]) < SEED_COUNT}
    if _digest(sorted(seed.values())) != SEED_IDS:
        raise ValueError("Unexpected train-clean-100 recording IDs")
    picked = select(seed.values(), combined.values())
    counts = (
        len(seed),
        len({k.split("-")[0] for k in seed.values()}),
        len(combined) - len(seed),
        len(picked),
    )
    if (
        counts != (SEED_COUNT, SEED_READERS, EXTRA_COUNT, 4 * READERS)
        or _digest(picked) != SELECTED
    ):
        raise ValueError("Unexpected training split or sample")
    if short:
        lengths = _table(root / "data/train/utt2num_frames")
        picked = shortest(seed.values(), combined, picked, lengths)
        if len(picked) != 2 * READERS or _digest(picked) != BRIEF:
            raise ValueError("Changed short training sample")
    return seed, combined, picked


def _verify(base, audio, seed, combined, picked):
    """Check known PCM inventories and normalized labels *after* sampling."""
    # Reproduce clean_fit's digest over the disjoint, verified training
    # inventories without reading the 100h WAVs a second time.
    inventory = hashlib.sha256(bytes.fromhex(fit.SEED))
    data = base / fit.WORK / "data/train"
    raw = (data / "text").read_bytes()
    if hashlib.sha256(raw).hexdigest() != fit.TRAIN_TEXT:
        raise ValueError("Unexpected clean-460 labels")
    labels = dict(line.split(maxsplit=1) for line in raw.decode().splitlines())
    waves = _table(data / "wav.scp")
    reverse = {k: u for u, k in combined.items()}
    if not labels.keys() == waves.keys() == combined.keys():
        raise ValueError("Incomplete training tables")
    selected, seen, hashes = set(picked), set(), set()
    result = {}
    for index in range(libri_360.SHARDS):
        folder = audio / f"{index:04}"
        raw = (folder / "manifest.tsv").read_bytes()
        inventory.update(raw)
        for line in raw.decode().splitlines():
            key, digest, size, text = line.split("\t")
            if key in seen or digest in hashes:
                raise ValueError("Duplicate recording or waveform")
            seen.add(key)
            hashes.add(digest)
            if key in selected:
                utt = reverse[key]
                path = folder / f"{key}.wav"
                if path != Path(waves[utt]) or path.resolve() != path or labels[utt] != text:
                    raise ValueError("Mismatched audio or label")
                result[key] = (utt, path, int(size), digest, text)
    if inventory.hexdigest() != fit.COMBINED:
        raise ValueError("Changed training audio manifest")
    if seen != set(reverse) - set(seed.values()) or result.keys() != selected:
        raise ValueError("Selected records must be exclusively train-clean-360")
    return result


def _matrix(root, value, utt, samples):
    """Read one compressed MFCC record under its original key. Never re-quantize."""
    path, offset = value.rsplit(":", 1)
    path = Path(path)
    if (
        path.parent != root / "mfcc"
        or not re.fullmatch(r"raw_mfcc_train\.[1-9][0-9]*\.ark", path.name)
        or path.resolve() != path
        or not offset.isdecimal()
        or int(offset) <= len(utt)
    ):
        raise ValueError("Expected a local training MFCC archive")
    # Kaldi speech-feature CM header, four uint16 percentiles per column, uint8 samples.
    frames = 1 + (samples - 400) // 160
    if not 8 < frames < 60000:
        raise ValueError("Unexpected training duration")
    token = utt.encode() + b" "
    size = 21 + 13 * (8 + frames)
    with path.open("rb") as f:
        f.seek(int(offset) - len(token))
        if f.read(len(token)) != token:
            raise ValueError("Feature offset belongs to another training utterance")
        raw = f.read(size)
    if (
        len(raw) != size
        or not raw.startswith(b"\0BCM ")
        or struct.unpack_from("<ii", raw, 13) != (frames, 13)
    ):
        raise ValueError("Expected complete compressed 13-D training MFCCs")
    return raw, frames


def _cmvn(base, work, data):
    subprocess.run(
        [
            base / "env/bin/compute-cmvn-stats",
            f"--spk2utt=ark:data/{data.name}/spk2utt",
            f"scp:data/{data.name}/feats.scp",
            f"ark,scp:cmvn.ark,data/{data.name}/cmvn.scp",
        ],
        cwd=work,
        check=True,
        env={
            "LC_ALL": "C",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
        },
    )


def _check_tables(work, target, split, count):
    """Derive every absolute SCP offset from the pinned per-clip CMVN counts."""
    tables = defaultdict(list)
    offset = 0
    with (work / "cmvn.ark").open("rb") as f:
        for i in range(count):
            speaker = f"clip{i:04}"
            anon = f"{speaker}-{i:06}"
            head = speaker.encode() + b" "
            if f.read(len(head)) != head:
                raise ValueError("CMVN key mismatch")
            tables["cmvn.scp"].append(f"{speaker} {target}/cmvn.ark:{f.tell()}\n")
            if f.read(15) != b"\0BDM " + struct.pack("<BiBi", 4, 2, 4, 14):
                raise ValueError("Unexpected CMVN header")
            frames = int(struct.unpack("<28d", f.read(224))[13])
            offset += len(anon) + 1
            tables["feats.scp"].append(f"{anon} {target}/feats.ark:{offset}\n")
            offset += 21 + 13 * (8 + frames)
            tables["utt2spk"].append(f"{anon} {speaker}\n")
            tables["spk2utt"].append(f"{speaker} {anon}\n")
            wav = f"audio/{i:04}.wav"
            if not (work / wav).is_file() or (work / wav).resolve() != work / wav:
                raise ValueError("Missing or linked calibration WAV")
            tables["wav.scp"].append(f"{anon} {target / wav}\n")
        if f.read(1):
            raise ValueError("Trailing CMVN data")
    for name, lines in tables.items():
        path = work / "data" / split / name
        if path.resolve() != path or path.read_bytes() != "".join(lines).encode():
            raise ValueError(f"Changed rank calibration index: {name}")


def prepare(base, audio, target, *, short=False):
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    base, audio, target = map(Path.resolve, (base, audio, target))
    if target.is_relative_to(base) or target.is_relative_to(audio):
        raise ValueError("Expected an output directory outside the training inputs")
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(target)):
        raise ValueError("Unsafe Kaldi output path")
    seed, combined, picked = _selection(base, short)
    rows = _verify(base, audio, seed, combined, picked)
    root = base / fit.WORK
    features = _table(root / "data/train/feats.scp")
    if features.keys() != combined.keys():
        raise ValueError("Incomplete training MFCCs")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        work = Path(folder)
        split = "brief" if short else "loo"
        data = work / "data" / split
        data.mkdir(parents=True)
        (work / "audio").mkdir()
        (work / "labels").mkdir()
        tables = defaultdict(list)
        frames = {}
        with (work / "feats.ark").open("wb") as f:
            for i, key in enumerate(picked):
                utt, path, samples, digest, text = rows[key]
                speaker = f"clip{i:04}"
                anon = f"{speaker}-{i:06}"
                wav = f"audio/{i:04}.wav"
                shutil.copyfile(path, work / wav)
                if (work / wav).stat().st_size != 44 + 2 * samples or sentences._pcm_digest(
                    work / wav
                ) != digest:
                    raise ValueError("Mismatched selected WAV")
                raw, frames[speaker] = _matrix(root, features[utt], utt, samples)
                f.write(anon.encode() + b" ")
                tables[data / "feats.scp"].append(f"{anon} feats.ark:{f.tell()}\n")
                f.write(raw)
                tables[data / "wav.scp"].append(f"{anon} {target / wav}\n")
                tables[data / "utt2spk"].append(f"{anon} {speaker}\n")
                tables[data / "spk2utt"].append(f"{speaker} {anon}\n")
                tables[work / "labels/text"].append(f"{anon} {text}\n")
                tables[work / "labels/id_map.tsv"].append(f"{anon}\t{key}\n")
        for path, lines in tables.items():
            path.write_text("".join(lines))
        _cmvn(base, work, data)
        for name in ("feats.scp", "cmvn.scp"):
            scp = data / name
            scp.write_text("".join(f"{k} {target / v}\n" for k, v in _table(scp).items()))
        report = {
            "seed_pcm_sha256": fit.SEED,
            "seed_train_sha256": TRAIN100,
            "combined_sha256": fit.COMBINED,
            "train_text_sha256": fit.TRAIN_TEXT,
            "selected_ids_sha256": BRIEF if short else SELECTED,
            "excluded_readers": SEED_READERS,
            "excluded_recordings": len(seed),
            "eligible": len(combined) - len(seed),
            "readers": len({k.split("-")[0] for k in picked}),
            "clips": len(picked),
            "frames": sum(frames.values()),
            "hours": sum(r[2] for r in rows.values()) / 16000 / 3600,
            "files": _files(work, split),
        }
        _check_tables(work, target, split, len(picked))
        (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        work.rename(target)
    return report


def references(root, keys):
    """Read only after the search. Defend both label content and key assignment."""
    root, keys = root.resolve(), list(keys)
    split = {4 * READERS: "loo", 2 * READERS: "brief"}.get(len(keys))
    if not split or len(set(keys)) != len(keys):
        raise ValueError("Expected one complete rank calibration set")
    _files(root, split)
    _check_tables(root, root, split, len(keys))
    labels, ids = (_table(root / "labels" / n) for n in ("text", "id_map.tsv"))
    if not labels.keys() == ids.keys() == set(keys):
        raise ValueError("Different recording keys in rank calibration data")
    return {k: text.split() for k, text in labels.items()}, ids


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--base", type=Path, default=kaldi_setup.BASE)
    p.add_argument("--short", action="store_true")
    args = p.parse_args()
    print(json.dumps(prepare(args.base, args.audio, args.target, short=args.short), indent=2))
