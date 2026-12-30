"""Score each official recording once and identify nested historical samples by corpus ID."""

from collections import Counter
from itertools import groupby

from . import kaldi_audit, kaldi_official, kaldi_score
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


def score(base, lang, hyps):
    """Accept completed predictions only. Do not let references influence recognition."""
    data = base / lang / "data/official"
    rows = kaldi_official.records(lang)
    mapping = kaldi_audit._table(data / "id_map.tsv")
    wav = kaldi_audit._table(data / "wav.scp")
    text = kaldi_audit._table(data / "text")
    speakers = kaldi_audit._table(data / "utt2spk")
    if len(set(speakers.values())) != len(rows) or any(
        table.keys() != mapping.keys() for table in (wav, text, speakers, hyps)
    ):
        raise ValueError("Expected independent utterances with complete predictions")
    for i, (path, label, _, key) in enumerate(rows):
        utt = f"official-{lang}-{i:04d}-{i:06d}"
        if (
            mapping.get(utt) != key
            or wav[utt] != str(path.resolve())
            or text[utt].split() != tokens(label, lang)
        ):
            raise ValueError("Official export differs from source")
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
    latest = {r["id"]: r for r in rows if r["sample"] == "blind"}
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
