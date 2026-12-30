"""Check published totals without downloading recordings or running Kaldi."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from experiments.asr.kaldi_audit import identify


def read(kind, lang):
    with Path(__file__).with_name(f"kaldi-{kind}-{lang}.csv").open() as data:
        rows = list(csv.DictReader(data))
    assert {r["lang"] for r in rows} == {lang}
    return rows


def totals(rows):
    return tuple(sum(int(r[k]) for r in rows) for k in ("clips", "reference", "final"))


@pytest.mark.parametrize(
    "lang,speakers,full,new,blind",
    [
        ("en", 40, (2620, 52576, 6254), (2230, 44501, 5254), (1761, 372, 185)),
        ("zh", 20, (7176, 104765, 17090), (6786, 99050, 16144), (1220, 336, 187)),
    ],
)
def test_coverage_and_nested_blind_scores(lang, speakers, full, new, blind):
    rows = read("official", lang)
    groups = defaultdict(list)
    assert len({(r["sample"], r["speaker"]) for r in rows}) == len(rows)
    assert len({r["speaker"] for r in rows}) == speakers
    for row in rows:
        groups[row["sample"]].append(row)
        assert int(row["clips"]) > 0 and int(row["reference"]) > 0
        assert abs(int(row["recognized"]) - int(row["reference"])) <= int(row["final"])
    assert totals(rows) == full
    assert totals(groups.pop("new")) == new
    assert {k: totals(v)[0] for k, v in groups.items()} == {
        "sentences": 20,
        "holdout": 100,
        "fresh": 100,
        "confirmation": 50,
        "checkset": 40,
        "blind": 80,
    }

    paired = read("blind", lang)
    assert len(paired) == len({r["id"] for r in paired}) == 80
    assert tuple(sum(int(r[k]) for r in paired) for k in ("reference", "seed", "final")) == blind
    by_speaker = defaultdict(Counter)
    for r in paired:
        assert r["split"] == "blind"
        _, speaker = identify(lang, r["id"])
        by_speaker[speaker].update(clips=1, reference=int(r["reference"]), final=int(r["final"]))
    assert dict(by_speaker) == {
        r["speaker"]: {k: int(r[k]) for k in ("clips", "reference", "final")}
        for r in groups["blind"]
    }


@pytest.mark.parametrize(
    "lang,speakers,expected",
    [
        ("en", 40, [(6867, 778, 778), (7113, 778, 730), (6565, 830, 736)]),
        ("zh", 20, [(2372, 504, 504), (2382, 456, 326), (2266, 441, 279)]),
    ],
)
def test_sessions_are_balanced_and_first_utterances_match(lang, speakers, expected):
    rows = read("sessions", lang)
    assert len({r["id"] for r in rows}) == len(rows) == speakers * 24
    assert {r["id"] for r in rows}.isdisjoint(r["id"] for r in read("blind", lang))
    groups = Counter()
    for i in range(0, len(rows), 3):
        triple = rows[i : i + 3]
        (speaker,) = {identify(lang, r["id"])[1] for r in triple}
        groups[speaker] += 1
        assert [int(r["position"]) for r in triple] == [1, 2, 3]
        assert triple[0]["isolated"] == triple[0]["history"]
    assert len(groups) == speakers and set(groups.values()) == {8}
    for j, target in enumerate(expected):
        assert (
            tuple(sum(int(r[k]) for r in rows[j::3]) for k in ("reference", "isolated", "history"))
            == target
        )
