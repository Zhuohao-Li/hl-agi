"""Recount paired edit totals from score_dictation CSVs, without any audio or transcripts."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

SEED, TRIALS = 2026, 10_000
COLUMNS = ("reference", "wide", "frozen", "online")


def records(name):
    with Path(__file__).with_name(f"dictation-{name}.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == len({(r["lang"], r["id"]) for r in rows})
    seen = Counter()
    for row in rows:
        identity = row["lang"], row["speaker"]
        assert row["speaker"] and row["lang"] in {"zh", "en"}
        assert row["seen_text"] in {"0", "1"}
        assert int(row["prior_clips"]) == seen[identity]
        assert int(row["reference"]) > 0 and min(int(row[c]) for c in COLUMNS) >= 0
        assert seen[identity] or row["frozen"] == row["online"]
        seen[identity] += 1
    return rows


def record_totals(rows):
    return np.array([[int(r[col]) for col in COLUMNS] for r in rows], dtype=np.int64)


def outcome(d):
    return "/".join(str(np.count_nonzero(x)) for x in (d > 0, d == 0, d < 0))


def summarize(rows):
    speakers = sorted({row["speaker"] for row in rows})
    units = record_totals(rows)
    totals = units.sum(axis=0)
    grouped = np.array(
        [record_totals([r for r in rows if r["speaker"] == s]).sum(axis=0) for s in speakers]
    )
    assert (grouped.sum(axis=0) == totals).all()
    print(
        f"{len(rows)} clips {len(speakers)} speakers {totals[0]} tokens",
        [(int(e), round(100 * e / totals[0], 4).item()) for e in totals[1:]],
    )
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, len(speakers), (TRIALS, len(speakers)))
    sums = grouped[sample].sum(axis=1)
    for k in (1, 2):
        gains = units[:, k] - units[:, k + 1]
        speaker_gains = grouped[:, k] - grouped[:, k + 1]
        improvements = 100 * (sums[:, k] - sums[:, k + 1]) / sums[:, 0]
        lo, hi = np.quantile(improvements, [0.025, 0.975], method="linear")
        interval = f"[{lo:+.4f}, {hi:+.4f}]" if len(speakers) > 1 else "n/a (one speaker)"
        print(
            f" {COLUMNS[k]} -> {COLUMNS[k + 1]} {gains.sum():+} edits "
            f"{100 * gains.sum() / totals[0]:+.4f}pp {interval} "
            f"clip W/T/L={outcome(gains)}, speaker W/T/L={outcome(speaker_gains)}"
        )


if __name__ == "__main__":
    for name in ("dev", "holdout"):
        rows = records(name)
        for lang in ("zh", "en"):
            group = [r for r in rows if r["lang"] == lang]
            unseen = [r for r in group if r["seen_text"] == "0"]
            repeat = [r for r in group if r["prior_clips"] != "0"]
            print(name, lang, "train text overlaps", len(group) - len(unseen))
            summarize(group)
            if len(unseen) < len(group):
                print(" Excluding exact training transcript matches, retained history")
                summarize(unseen)
            if repeat:
                print(" Only clips with at least one previous correction")
                summarize(repeat)
