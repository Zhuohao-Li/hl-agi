"""Compare package-bound, independent official scores without reading transcripts."""

import argparse
import csv
import gzip
import json
import re
from collections import Counter
from pathlib import Path

from .kaldi_impact import impact
from .small_eval import _distribution

_BASELINE = {"en": "context-official-en.csv", "zh": "mmi-official-zh.csv"}


def _read(path):
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _identity(rows, lang):
    identities = set()
    for r in rows:
        if r["lang"] != lang or r.get("protocol", "isolated") != "isolated":
            raise ValueError("Expected independent recordings in one language")
        identities.add(
            (
                r["package_sha256"],
                int(r["package_bytes"]),
                r.get("features", "batch"),
                r.get("cache_sha256"),
                int(r.get("cache_bytes", 0)),
            )
        )
    if len(identities) != 1:
        raise ValueError("Missing or mixed package identity")
    digest, size, features, cache, expanded = identities.pop()
    if not re.fullmatch("[0-9a-f]{64}", digest) or size < 1 or features not in ("batch", "per-wav"):
        raise ValueError("Invalid package identity")
    if (cache, expanded) != (None, 0) and (
        not re.fullmatch("[0-9a-f]{64}", cache or "") or expanded < 1
    ):
        raise ValueError("Invalid expanded cache identity")
    return digest, size, features, cache, expanded


def _groups(rows, lang, *, legacy=False):
    """Index by disjoint speaker partitions. Legacy reports also contain pooled results."""
    length, error = ("isolated_length", "isolated") if legacy else ("recognized", "final")
    result = {}
    for row in rows:
        key = row["sample"], row["speaker"]
        n, ref, out, edits = (int(row[k]) for k in ("clips", "reference", length, error))
        if row["lang"] != lang or not all(key) or key in result:
            raise ValueError("Mismatched or repeated speaker group")
        if n < 1 or ref < n or out < 0 or not abs(ref - out) <= edits <= ref + out:
            raise ValueError("Impossible speaker counts")
        result[key] = n, ref, edits
    return result


def _summary(rows, hist, lang):
    n, old, new, wins, lo, hi = impact(rows, lang, "before", "after", grouped=True)
    _, exact, mean = _distribution(hist, lang, False)
    return {
        "recordings": hist.total(),
        "reference": n,
        "before": old,
        "errors": new,
        "rate": new / n,
        "exact": exact,
        "mean_rate": mean,
        "speakers_better_tied_worse": tuple(map(int, wins)),
        "saved_points": 100 * (old - new) / n,
        "saved_points_95": [float(lo), float(hi)],
    }


def compare(lang, scores, histogram, *, against=None, budget=None, directory=Path(__file__).parent):
    """Require the same audio partition, adaptation and feature protocol for both sides."""
    scored, frequency = _read(scores), _read(histogram)
    digest, size, features, cache, expanded = key = _identity(scored, lang)
    if key != _identity(frequency, lang):
        raise ValueError("Histogram belongs to a different release or feature protocol")
    if budget is not None and size >= budget:
        raise ValueError("Release exceeds strict byte limit")
    original = _groups(_read(directory / _BASELINE[lang]), lang, legacy=True)
    if against is None:
        if features != "batch":
            raise ValueError("Provide a per-wav baseline with --against")
        base, baseline = original, _BASELINE[lang]
    else:
        older = _read(against)
        baseline, _, method, _, _ = _identity(older, lang)
        if method != features:
            raise ValueError("Different feature protocols")
        base = _groups(older, lang)
    current = _groups(scored, lang)
    if not (original.keys() == base.keys() == current.keys()):
        raise ValueError("Missing official speaker group")
    paired, expected = [], Counter()
    for k, (count, ref, errors) in current.items():
        if original[k][:2] != (count, ref) or base[k][:2] != (count, ref):
            raise ValueError("Different recordings or reference lengths")
        sample, speaker = k
        paired.append(
            {
                "lang": lang,
                "sample": sample,
                "speaker": speaker,
                "clips": count,
                "reference": ref,
                "before": base[k][2],
                "after": errors,
            }
        )
        for field, value in enumerate((count, ref, errors)):
            expected[sample, field] += value
    hist, actual = Counter(), Counter()
    for r in frequency:
        sample = r["sample"]
        count, n, e = (int(r[field]) for field in ("clips", "reference", "errors"))
        if count < 1 or n < 1 or e < 0 or (sample, n, e) in hist:
            raise ValueError("Invalid or repeated histogram bin")
        hist[sample, n, e] = count
        for field, value in enumerate((1, n, e)):
            actual[sample, field] += count * value
    if actual != expected:
        raise ValueError("Histogram totals disagree with speaker scores")
    return {
        "lang": lang,
        "package_sha256": digest,
        "package_bytes": size,
        "cache_sha256": cache,
        "cache_bytes": expanded if cache else None,
        "features": features,
        "baseline": baseline,
        "all": _summary(paired, hist, lang),
        "new": _summary(
            [r for r in paired if r["sample"] == "new"],
            Counter({k: v for k, v in hist.items() if k[0] == "new"}),
            lang,
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=_BASELINE)
    parser.add_argument("scores", type=Path)
    parser.add_argument("histogram", type=Path)
    parser.add_argument("--against", type=Path, help="A second package-bound small_eval report")
    parser.add_argument("--budget", type=int, help="Exclusive upper bound in bytes")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
