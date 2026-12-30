"""Speaker-balanced enlargement of the official validation sets, 120 + 120 clips.

AISHELL-1 dev (Apache 2.0) and LibriSpeech dev-clean (CC BY 4.0), attribution
and revisions as in kaldi_validation. For a cold cache use curl plus PyArrow:
uv run --with pyarrow==21.0.0 python -m experiments.asr.kaldi_confirm --audit
After preparation records() verifies the locked selection and PCM offline.
"""

import argparse
import io
import json
import wave
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryFile

from . import aishell_train, kaldi_audit, kaldi_data, kaldi_setup, sentences
from . import kaldi_validation as validation

CACHE = validation.CACHE.with_name("kaldi_confirm")
SIZES = {
    "zh": (418949235, 402369720, 413413711, 414478578, 436400592),
    "en": (341833540,),
}
SOURCE_SHA256 = "935483ffb09f925bb59ba192f2994be08a772ea7a7947cfc84b0c3f889a47e50"
CORPUS_SHA256 = "55d543790e4e3ef5e0d85aff9aa5d7dbc630d2bd72f09201bb9992c746204c06"


def _index(lang, shard, size):
    """Fetch only the Parquet footer and ID/length metadata. Cache no transcript here."""
    saved = CACHE / f"index-{lang}-{shard}.json"
    if saved.exists():
        return json.loads(saved.read_bytes())
    import pyarrow.parquet as pq

    dataset, _, revision, _ = sentences.SOURCES[lang]
    if lang == "zh":
        name = f"data/validation-{shard:05d}-of-00005.parquet"
        fields = ["audio.path", "duration"]
    else:
        name = f"clean/validation/{shard:04d}.parquet"
        fields = ["text", "id"]
    url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{name}"

    def get(start, end):
        if not (0 <= start < end <= size and end - start < 200_000):
            raise ValueError("Unexpected development metadata range")
        # Allow space for curl's redirect headers even for a short final row group.
        offset = min(start, end - 2048)
        return aishell_train._range(url, offset, end)[start - offset :]

    trailer = get(size - 8, size)
    start = size - 8 - int.from_bytes(trailer[:4], "little")
    footer = get(start, size - 8) + trailer
    meta = pq.read_metadata(io.BytesIO(b"PAR1" + footer))
    with TemporaryFile(dir=CACHE) as out:
        out.write(b"PAR1")
        out.seek(start)
        out.write(footer)
        for i in range(meta.num_row_groups):
            group = meta.row_group(i)
            columns = {c.path_in_schema: c for c in map(group.column, range(group.num_columns))}
            first, last = (columns[f] for f in fields)
            lo = first.dictionary_page_offset or first.data_page_offset
            hi = (last.dictionary_page_offset or last.data_page_offset) + last.total_compressed_size
            out.seek(lo)
            out.write(get(lo, hi))
        out.seek(0)
        rows = pq.ParquetFile(out).read(columns=fields, use_threads=False).to_pylist()
    index = [
        (Path(r["audio"]["path"]).stem, round(r["duration"] * 16_000))
        if lang == "zh"
        else (r["id"], len(r["text"].split()))
        for r in rows
    ]
    saved.write_text(json.dumps(index))
    return index


def _select(lang, rows):
    """Each speaker contributes one fixed hash draw per length tertile, ties by ID."""
    used = set(validation._manifest())
    groups = defaultdict(list)
    for i, (key, length) in enumerate(rows):
        if (lang, i) not in used:
            speaker = kaldi_audit.identify(lang, key)[1]
            groups[speaker].append((length, key, i))
    selected = []
    for group in groups.values():
        group.sort()
        n = len(group)
        if n < 3:
            raise ValueError("Not enough validation clips per speaker")
        for j in range(3):
            block = group[j * n // 3 : (j + 1) * n // 3]
            _, key, index = min(block, key=lambda t: sha256(f"confirm/{t[1]}".encode()).digest())
            selected.append((lang, index, key))
    return sorted(selected)


def _lock(*, create=False):
    path = CACHE / "manifest.json"
    if create and not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        items = []
        for lang, sizes in SIZES.items():
            rows = [r for i, size in enumerate(sizes) for r in _index(lang, i, size)]
            if len(rows) != validation.TOTALS[lang]:
                raise ValueError("Unexpected official development set size")
            items.extend(_select(lang, rows))
        data = json.dumps((sentences.SOURCES, validation.TOTALS, items)).encode()
        if sha256(data).hexdigest() != SOURCE_SHA256:
            raise ValueError("Validation selection changed before audio download")
        path.write_bytes(data)
    data = path.read_bytes()
    if sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("Invalid validation manifest")
    items = json.loads(data)[2]
    if data != json.dumps((sentences.SOURCES, validation.TOTALS, items)).encode():
        raise ValueError("Official development source changed")
    return items


def _manifest():
    return [(lang, i) for lang, i, _ in _lock()]


def records():
    return sentences._load(CACHE, _manifest(), CORPUS_SHA256, "kaldi_confirm")


def prepare():
    items = _lock(create=True)
    manifest = [(lang, i) for lang, i, _ in items]
    try:
        sentences._verify(CACHE, manifest, CORPUS_SHA256)
        return
    except (FileNotFoundError, ValueError, KeyError, TypeError, wave.Error, EOFError):
        pass
    pending = CACHE / "pending"
    pending.mkdir(exist_ok=True)
    missing = []
    for lang, i in manifest:
        wav = pending / f"{lang}-{i:04d}.wav"
        if not wav.exists() or not wav.with_suffix(".json").exists():
            missing.append((lang, i))
    if missing:
        zh_ids = {i: key for lang, i, key in items if lang == "zh"}
        validation._download(pending, missing, zh_ids=zh_ids)
    for wav, *_ in sentences._verify(pending, manifest, CORPUS_SHA256):
        for path in (wav, wav.with_suffix(".json")):
            path.replace(CACHE / path.name)


def verify_disjoint(base=kaldi_setup.BASE):
    rows = records()
    for lang in SIZES:
        training, earlier, _ = kaldi_audit.audit(lang, base)
        sample = kaldi_audit.inventory(lang, ((p, key) for p, _, l, key in rows if l == lang))
        kaldi_audit._combined({**earlier, "confirm": sample})
        for name, source in training.items():
            if any(sample.overlap(source)):
                raise ValueError(f"{lang} confirm overlaps {name} by ID, PCM or speaker")
        print(lang, "confirm unique IDs, PCM, natural speakers", sample.counts())
    return rows


def export(base, *, audit=False):
    rows = verify_disjoint(base) if audit else records()
    for lang in SIZES:
        chosen = [(p, text, key) for p, text, language, key in rows if language == lang]
        items = [
            (p, text, f"confirm-{lang}-{i:03d}", key) for i, (p, text, key) in enumerate(chosen)
        ]
        n, speakers = kaldi_data.write_rows(lang, base / lang, "confirm", items)
        print(f"{lang} confirm {n} utterances, {speakers} independent speaker IDs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=kaldi_setup.BASE)
    parser.add_argument("--audit", action="store_true", help="Check seed, scale and older splits")
    args = parser.parse_args()
    prepare()
    export(args.base, audit=args.audit)
    print("Verified confirm SHA-256", CORPUS_SHA256)


if __name__ == "__main__":
    main()
