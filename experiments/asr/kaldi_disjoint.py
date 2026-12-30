"""Compare full official tests to the exact sources of a Kaldi acoustic fit.

    python -m experiments.asr.kaldi_disjoint en .cache/kaldi/wide/en
    python -m experiments.asr.kaldi_disjoint zh .cache/kaldi/corpus/zh

The training root uses kaldi_expand's train.sha256 and data/train tables.
Only local, pinned source loaders are used. Never execute a wav.scp entry.
"""

import argparse
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from . import (
    aishell_more,
    aishell_rest,
    aishell_train,
    kaldi_audit,
    kaldi_official,
    libri_more,
    libri_rest,
    libri_train,
)
from .speech import tokens

SOURCES = {
    "en": (libri_train, libri_more, libri_rest),
    "zh": (aishell_train, aishell_more, aishell_rest),
}


def _sources(lang, paths):
    """Load only caches represented in the export, even for partial AISHELL fits."""
    wanted = defaultdict(list)
    for path in paths:
        for module in SOURCES[lang]:
            if path.is_relative_to(module.CACHE):
                wanted[module].append(path.relative_to(module.CACHE))
                break
        else:
            raise ValueError("Training waveform is outside the pinned source caches")
    for module, names in wanted.items():
        if module is aishell_rest:
            shards = []
            for name in names:
                match = re.fullmatch(r"shard-([0-9]{2})", name.parts[0])
                if not match:
                    raise ValueError("Unknown AISHELL training shard")
                shards.append(int(match[1]))
            yield from module.records(max(shards) + 1)
        else:
            yield from module.records()


def _workspace(root, lang):
    """Verify snapshots against their source, which retains the original ID table."""
    stamp = root / "train.sha256"
    digest = stamp.read_text().strip()
    marker = root / "exp/sat/.complete"
    if marker.exists() and marker.read_text().strip() != digest:
        raise ValueError("Model and training manifest differ")
    directory = root / "data/train"
    if (root / "source").exists():
        name = (root / "source").read_text().strip()
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError("Invalid snapshot source")
        source = root.parent.parent / name / lang
        if (source / "train.sha256").read_text().strip() != digest:
            raise ValueError("Snapshot and source training manifest differ")
        for name in ("wav.scp", "text", "utt2spk", "spk2utt", "feats.scp"):
            if (directory / name).read_bytes() != (source / "data/train" / name).read_bytes():
                raise ValueError("Snapshot training data differs from its source")
        directory = source / "data/train"
    elif not directory.exists() and stamp.is_symlink():
        directory = stamp.resolve(strict=True).parent / "data/train"
    return directory, digest


def training(root, lang):
    """Validate every exported utterance and recreate the pre-sort training digest."""
    directory, expected = _workspace(root, lang)
    ids = kaldi_audit._table(directory / "id_map.tsv")
    paths = kaldi_audit._table(directory / "wav.scp")
    requested = set(ids.values())
    selected = {}
    for path, text, speaker, key in _sources(lang, map(Path, paths.values())):
        if key in requested:
            if key in selected:
                raise ValueError("Ambiguous training source ID")
            selected[key] = (path, text, speaker)
    if selected.keys() != requested or len(requested) != len(ids):
        raise ValueError("Missing or duplicate training ID")
    available = {key: row[0] for key, row in selected.items()}
    inventory = kaldi_audit.exported(directory, lang, available)
    labels = kaldi_audit._table(directory / "text")
    if labels.keys() != ids.keys():
        raise ValueError("Training transcript keys do not match")
    speakers = defaultdict(list)
    manifest = sha256()
    # kaldi_data assigns a global position before sorting by speaker.
    for i, utt in enumerate(sorted(ids, key=lambda u: u.rsplit("-", 1)[-1])):
        key = ids[utt]
        _, text, speaker = selected[key]
        if utt != f"{speaker}-{i:06d}" or kaldi_audit.identify(lang, key)[1] != speaker:
            raise ValueError("Incorrect training position or source speaker")
        if labels[utt].split() != tokens(text, lang):
            raise ValueError("Training transcript does not match source")
        speakers[speaker].append(utt)
        manifest.update(f"{speaker}\t{key}\t{text}\n".encode())
    groups = kaldi_audit._table(directory / "spk2utt")
    if {speaker: value.split() for speaker, value in groups.items()} != speakers:
        raise ValueError("Incorrect training speaker groups")
    if manifest.hexdigest() != expected:
        raise ValueError("Training manifest differs from the verified sources")
    return inventory


def audit(root, lang):
    """Return two inventories only if IDs, decoded PCM and natural speakers are disjoint."""
    train = training(root, lang)
    rows = kaldi_official.records(lang)
    official = kaldi_audit.inventory(lang, ((path, key) for path, _, _, key in rows))
    overlap = train.overlap(official)
    if any(overlap):
        raise ValueError(f"Official overlap (IDs, PCM, natural speakers): {overlap}")
    return train, official


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=SOURCES)
    parser.add_argument("root", type=Path, help="Workspace containing train.sha256")
    args = parser.parse_args()
    train, official = audit(args.root.resolve(), args.lang)
    print("lang split IDs PCM natural_speakers")
    print(args.lang, "training", *train.counts())
    print(args.lang, "official", *official.counts())
    print(args.lang, "overlap", *train.overlap(official))


if __name__ == "__main__":
    main()
