"""Check the published ten-way replay without downloading or decoding audio."""

import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path

from experiments.asr import commands, score_commands
from experiments.asr.online_match import BUDGET

# Reference labels in the verified score_commands.stream(lang, "test") order.
ORDER = {
    "en": "2f8f2dbe617be508b50ddf2b34b0bcce3e03650fe01e9abbe2f0b9cec94a3e10",
    "zh": "1a1d32bc0238ca607ecf2fbdcce2abf7f99a0edcbe55e3953a5addaaa7eef038",
}


def test_command_replay():
    with Path(__file__).with_name("commands-test.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == score_commands.FIELDS
        rows = list(reader)
    assert [r["lang"] for r in rows] == ["en"] * 300 + ["zh"] * 100
    # First and later correct counts in rules, templates, combined order.
    for lang, group, first, later, updates, peak in (
        ("en", rows[:300], (3, 0, 6), (162, 254, 256), 67, 5606),
        ("zh", rows[300:], (3, 0, 3), (51, 65, 66), 62, 6440),
    ):
        labels = [r["reference"] for r in group]
        assert sha256("\n".join(labels).encode()).hexdigest() == ORDER[lang]
        words = commands.WORDS[lang]
        assert Counter(labels) == dict.fromkeys(words, len(group) // 10)
        seen = set()
        hits = Counter()
        for index, row in enumerate(group):
            label = row["reference"]
            assert row["split"] == "test" and row["index"] == str(index)
            assert row["first"] == str(int(label not in seen))
            assert row["rules"] in words and row["combined"] in words
            if index:
                assert row["templates"] in seen
            else:
                assert not row["templates"] and row["rules"] == row["combined"]
            assert row["updated"] in {"0", "1"}
            assert 6 < int(row["memory_bytes"]) <= BUDGET
            if row["updated"] == "0":
                assert row["templates"] == label
                assert row["memory_bytes"] == group[index - 1]["memory_bytes"]
            for method in score_commands.METHODS:
                hits[label not in seen, method] += row[method] == label
            seen.add(label)
        assert tuple(hits[True, key] for key in score_commands.METHODS) == first
        assert tuple(hits[False, key] for key in score_commands.METHODS) == later
        assert sum(int(r["updated"]) for r in group) == updates
        assert max(int(r["memory_bytes"]) for r in group) == int(group[-1]["memory_bytes"]) == peak
