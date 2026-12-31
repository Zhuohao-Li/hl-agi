"""Check every replayed prediction against the published counts with Python 3 alone."""

import base64
import csv
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
CSV = HERE.parents[1] / "experiments/asr/english-hl-compact.csv"


def load():
    page = (HERE / "replay.html").read_text(encoding="utf-8")
    return json.loads(
        page.split('<script id="replay-data" type="application/json">')[1].split("</script>")[0]
    )


def distance(ref, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for i, word in enumerate(ref, 1):
        following = [i]
        for j, other in enumerate(hypothesis):
            following.append(min(row[j] + (word != other), 1 + row[j + 1], 1 + following[j]))
        row = following
    return row[-1]


def replay(row, cutoff=0):
    _, _, leaders, alternatives, _ = row
    result = leaders.copy()
    for slot, word, score in alternatives:
        if score > cutoff:
            result[slot] = word
    return [token for token in result if token]


def test_replay_matches_each_published_id():
    with CSV.open(encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    rows = load()["rows"]
    assert len(records) == len(rows) == len({r[0] for r in rows}) == 1025
    assert len({r[0].split("-")[0] for r in rows}) == 40
    transitions = Counter()
    saved = 0
    for i, row in enumerate(rows):
        expected = records[i]
        key, before, leaders, edits, reference = row
        assert len(edits) == len({j for j, _, _ in edits})
        for j, token, score in edits:
            assert 0 <= j < len(leaders) and token != leaders[j]
            assert math.isfinite(score) and score > 0
        assert 0 not in reference
        after = distance(reference, replay(row))
        assert key == expected["id"]
        assert (before, after, len(reference)) == tuple(
            int(expected[k]) for k in ("previous", "margin", "reference")
        )
        transitions[before == 0, after == 0] += 1
        if before and after:
            saved += before - after
    assert transitions == {
        (True, True): 400,
        (False, True): 19,
        (True, False): 22,
        (False, False): 584,
    }
    assert saved == 40


def test_illustrations_change_at_their_own_scores():
    data = load()
    examples = data["examples"]
    rows = {r[0]: r for r in data["rows"]}
    expected = {
        "2035-147961-0036": ("option", "auction", "auction"),
        "2035-147961-0024": ("left", "laughed", "left"),
    }
    assert examples.keys() == expected.keys()
    for key, ex in examples.items():
        assert len(base64.b64decode(ex["audio"], validate=True)) > 30_000
        assert len(ex["peaks"]) == 108 and max(ex["peaks"]) == 100
        row = rows[key]
        ((j, _, score),) = row[3]
        old, new, answer = expected[key]
        assert [ex["words"][seq[j]] for seq in (row[2], replay(row), row[4])] == [old, new, answer]
        assert ex["words"][replay(row, score)[j]] == old
        assert ex["words"][replay(row, 0.2)[j]] == ("option" if key.endswith("0036") else "laughed")


def test_cutoffs():
    rows = load()["rows"]
    words = sum(len(row[4]) for row in rows)
    assert words == 20402
    before = [r[1] for r in rows]
    assert (sum(before), before.count(0)) == (1617, 422)
    print(
        f"Context table   {sum(before)}/{words} = {sum(before) / words:.4%}, {before.count(0)} exact"
    )
    for cutoff, totals in [(0, (1581, 419)), (0.2, (1586, 415)), (0.7, (1619, 418))]:
        errors = [distance(row[4], replay(row, cutoff)) for row in rows]
        assert (sum(errors), errors.count(0)) == totals
        print(
            f"Cutoff {cutoff:.2f}     {sum(errors)}/{words} = {sum(errors) / words:.4%}, {errors.count(0)} exact"
        )


if __name__ == "__main__":
    test_replay_matches_each_published_id()
    test_illustrations_change_at_their_own_scores()
    test_cutoffs()
