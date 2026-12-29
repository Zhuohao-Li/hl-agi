"""Speaker codes for Kaldi speaker-level normalization and fMLLR.

LibriSpeech keys use speaker-chapter-utterance. AISHELL-1 (Beijing Shell
Shell Technology, Apache 2.0, https://www.openslr.org/33/) uses filenames
BAC009SxxxxWyyyy.wav. The source is knoveleng/aishell1-mandarin on Hugging
Face, at the revision pinned in sentences.SOURCES.

To audit, use curl and PyArrow with the existing local fresh split:
uv run --no-project --python 3.12 --with pyarrow==21.0.0 python -m experiments.asr.kaldi_groups
Pass --rebuild to print the mapping. The speaker helper fetches only Parquet
footers and metadata columns, then checks path and transcript row alignment.
"""

import argparse
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from . import fresh, sentences, speakers

_HOLDOUT = speakers.mapping()

# Each tuple lists zero-based AISHELL-1 test row indices, never clip offsets.
_FRESH_ROWS = {
    "S0764": (53, 125, 197, 269, 340),
    "S0765": (412, 484, 556, 627, 699),
    "S0766": (771, 843, 914, 986, 1058),
    "S0767": (1130, 1201, 1273, 1345, 1417),
    "S0768": (1489, 1560, 1632, 1704, 1776),
    "S0769": (1847, 1919, 1991, 2063, 2134),
    "S0770": (2206, 2278, 2350, 2421, 2493),
    "S0901": (2565, 2637, 2708, 2780, 2852),
    "S0902": (2924, 2995, 3067, 3139, 3211),
    "S0903": (3283, 3354, 3426, 3498, 3570),
    "S0904": (3641, 3713, 3785, 3857, 3928),
    "S0905": (4000, 4072, 4144, 4215, 4287),
    "S0906": (4359, 4431, 4502, 4574, 4646),
    "S0907": (4718, 4789, 4861, 4933, 5005),
    "S0908": (5077, 5148, 5220, 5292, 5364),
    "S0912": (5435, 5507, 5579, 5651, 5722),
    "S0913": (5794, 5866, 5938, 6009, 6081),
    "S0914": (6153, 6225, 6296, 6368, 6440),
    "S0915": (6512, 6583, 6655, 6727, 6799),
    "S0916": (6871, 6942, 7014, 7086, 7158),
}
_FRESH = {f"zh-{i:04d}": speaker for speaker, indices in _FRESH_ROWS.items() for i in indices}


def speaker_id(lang: str, split: str, key: str) -> str:
    """Resolve one verified corpus key. Fail if a speaker cannot be identified."""
    if split not in ("fresh", "holdout"):
        raise ValueError("Expected an evaluation split")
    if lang == "en":
        match = re.fullmatch(r"([0-9]+)-[0-9]+-[0-9]+", key)
        if not match:
            raise ValueError(f"Invalid LibriSpeech key: {key}")
        return match[1]
    if lang != "zh":
        raise ValueError("Unknown language")
    return (_HOLDOUT if split == "holdout" else _FRESH)[key]


def audit():
    """Recover fresh IDs from verified local rows and public path metadata."""
    import pyarrow as pa

    local = {key: text for _, text, lang, key in fresh.records() if lang == "zh"}
    ids = [i for lang, i in fresh._manifest() if lang == "zh"]
    if set(local) != {f"zh-{i:04d}" for i in ids} or len(local) != len(ids):
        raise ValueError("Local and manifest fresh keys differ")
    with ThreadPoolExecutor(max_workers=3) as pool:
        data = pa.concat_tables(list(pool.map(speakers._shard, enumerate(speakers._SIZES))))
    if len(data) != sentences.SOURCES["zh"][-1]:
        raise ValueError("Unexpected AISHELL-1 test row count")
    groups = defaultdict(list)
    for i, row in zip(ids, data.take(ids).to_pylist(), strict=True):
        match = re.fullmatch(r"BAC009(S[0-9]{4})W[0-9]{4}\.wav", row["audio"]["path"])
        if not match or row["text"] != local[f"zh-{i:04d}"]:
            raise ValueError(f"Fresh metadata mismatch at row {i}")
        groups[match[1]].append(i)
    return {speaker: tuple(indices) for speaker, indices in sorted(groups.items())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    groups = audit()
    if args.rebuild:
        for speaker, indices in groups.items():
            print(f'    "{speaker}": {indices},')
    elif groups != _FRESH_ROWS:
        raise ValueError("Fresh speaker grouping changed")
    else:
        print(f"Verified {len(_FRESH)} utterances from {len(groups)} speakers")
