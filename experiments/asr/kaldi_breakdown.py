"""Score each official recording once and identify nested historical samples by corpus ID."""

from collections import Counter
from itertools import groupby

from . import kaldi_audit, kaldi_blind, kaldi_official, kaldi_score
from .speech import tokens


def partitions(lang, rows):
    """Keep the blind subset and all other previous samples out of the new-only count."""
    labels = {}
    for sample in kaldi_official.EARLIER:
        name = sample.__name__.split(".")[-1].removeprefix("kaldi_")
        for language, i in sample._manifest():
            if language == lang:
                key = rows[i][3]
                if key in labels:
                    raise ValueError("Repeated historical recording")
                labels[key] = name
    return labels


def _check_tables(data, lang, split, rows, require_features=False):
    mapping = kaldi_audit._table(data / "id_map.tsv")
    wav = kaldi_audit._table(data / "wav.scp")
    text = kaldi_audit._table(data / "text")
    speakers = kaldi_audit._table(data / "utt2spk")
    groups = kaldi_audit._table(data / "spk2utt")
    if not rows or any(len(t) != len(rows) for t in (mapping, wav, text, speakers, groups)):
        raise ValueError(f"Wrong number of {split} records")
    width = 4 if split == "official" else 3
    for i, (path, label, language, key) in enumerate(rows):
        spk = f"{split}-{lang}-{i:0{width}d}"
        utt = f"{spk}-{i:06d}"
        if speakers.get(utt) != spk or groups.get(spk) != utt:
            raise ValueError("Expected one independent speaker per utterance")
        if (
            language != lang
            or mapping.get(utt) != key
            or wav.get(utt) != str(path.resolve())
            or text.get(utt, "").split() != tokens(label, lang)
        ):
            raise ValueError(f"{split} export differs from source")
    features = ((data / "feats.scp", mapping), (data / "cmvn.scp", groups))
    if require_features is not None and (require_features or any(p.exists() for p, _ in features)):
        for path, table in features:
            if not path.is_file() or kaldi_audit._table(path).keys() != table.keys():
                raise ValueError(f"Missing or inconsistent {split} {path.name}")
    return mapping


def verify_export(base, lang, split="official", *, require_features=False):
    """Verify the export. None skips stale feature indices only before regeneration."""
    if lang not in ("en", "zh") or split not in ("official", "blind"):
        raise ValueError("Expected en or zh and official or blind")
    if split == "official":
        rows = kaldi_official.records(lang)
    else:
        rows = [r for r in kaldi_blind.records() if r[2] == lang]
    return _check_tables(base / lang / "data" / split, lang, split, rows, require_features)


def checked_blind(base, lang, predictions):
    """Require complete baseline streams for kaldi_paired.paired, allowing empty outputs."""
    streams = list(predictions)
    expected = verify_export(base, lang, "blind")
    if not streams or any(hyps.keys() != expected.keys() for _, hyps in streams):
        raise ValueError("Incomplete blind predictions")
    return streams


def score(base, lang, hyps):
    """Accept completed predictions only. Do not let references influence recognition."""
    data = base / lang / "data/official"
    rows = kaldi_official.records(lang)
    mapping = _check_tables(data, lang, "official", rows)
    if hyps.keys() != mapping.keys():
        raise ValueError("Expected independent utterances with complete predictions")
    labels = partitions(lang, rows)
    return [
        {
            "lang": lang,
            "sample": labels.get(key, "new"),
            "id": key,
            "reference": n,
            "recognized": m,
            "final": e,
        }
        for key, n, m, e in kaldi_score.compare(data, hyps, characters=lang == "zh")
    ]


def summarize(rows):
    """Report counts per speaker and sample without publishing test sentences."""

    def group(row):
        lang = row["lang"]
        return lang, row["sample"], kaldi_audit.identify(lang, row["id"])[1]

    for (lang, sample, speaker), items in groupby(sorted(rows, key=group), group):
        counts = Counter()
        for row in items:
            counts.update({k: row[k] for k in ("reference", "recognized", "final")})
            counts["clips"] += 1
        yield {"lang": lang, "sample": sample, "speaker": speaker, **counts}


def paired(rows, baseline):
    """Compare a separately decoded blind baseline to the exact same official hypotheses."""
    latest = {}
    for row in rows:
        if row["sample"] == "blind":
            if row["id"] in latest:
                raise ValueError("Duplicate official blind recording")
            latest[row["id"]] = row
    result = []
    for r in baseline:
        key = kaldi_audit.identify(r["lang"], r["id"])[0]
        item = latest.pop(key, None)
        if not item or item["reference"] != r["reference"]:
            raise ValueError("Blind ID or reference mismatch")
        result.append({**r, "id": key, "final": item["final"]})
    if latest or not result:
        raise ValueError("Incomplete blind comparison")
    return result
