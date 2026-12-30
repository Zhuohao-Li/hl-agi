"""Synthetic paired scores for two speakers without audio or decoder dependencies."""

import csv
import gzip

import pytest

from experiments.asr import small_tradeoff as audit


def write(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_gzipped_evidence_preserves_pairing_and_utterance_histograms(tmp_path):
    def compressed(name, rows):
        source = write(tmp_path / name, rows)
        target = source.with_suffix(".csv.gz")
        target.write_bytes(gzip.compress(source.read_bytes(), mtime=0))
        return target

    scores, hist = sample(tmp_path, per=True)
    baseline = [dict(row, package_sha256="b" * 64) for row in scores]
    files = [
        compressed(name, rows)
        for name, rows in (("scores.csv", scores), ("hist.csv", hist), ("baseline.csv", baseline))
    ]

    def result(paths):
        scored, counts, older = paths
        return audit.compare("en", scored, counts, against=older, directory=tmp_path)

    assert result(files) == result([p.with_suffix("") for p in files])


def sample(tmp_path, *, per=False):
    score, counts, original = [], [], []
    identity = {"lang": "en", "package_bytes": 999, "package_sha256": "a" * 64}
    if per:
        identity["features"] = "per-wav"
    for group, speaker, n, old, new in [
        ("new", "a", 10, 4, 2),
        ("new", "b", 5, 0, 1),
        ("blind", "b", 1, 1, 0),
    ]:
        original.append(
            {
                "lang": "en",
                "sample": group,
                "speaker": speaker,
                "clips": 1,
                "reference": n,
                "isolated": old,
                "isolated_length": n,
                "offline": 0,
            }
        )
        score.append(
            dict(
                **identity,
                sample=group,
                speaker=speaker,
                reference=n,
                clips=1,
                final=new,
                recognized=n,
            )
        )
        counts.append(
            dict(**identity, protocol="isolated", sample=group, reference=n, errors=new, clips=1)
        )
    write(tmp_path / audit._BASELINE["en"], original)
    return score, counts


def compare(tmp, score, counts, **kw):
    return audit.compare(
        "en", write(tmp / "scores", score), write(tmp / "hist", counts), directory=tmp, **kw
    )


def test_totals_and_whole_speakers(tmp_path):
    scores, counts = sample(tmp_path)
    result = compare(tmp_path, scores, counts, budget=1000)
    all_rows, new = result["all"], result["new"]
    assert all_rows["errors"] == 3 and all_rows["before"] == 5
    assert all_rows["exact"] == 1 and all_rows["recordings"] == 3
    assert all_rows["rate"] == 3 / 16 and all_rows["mean_rate"] == pytest.approx(0.4 / 3)
    assert all_rows["speakers_better_tied_worse"] == (1, 1, 0)
    assert new["before"] == 4 and new["rate"] == 3 / 15
    assert new["speakers_better_tied_worse"] == (1, 0, 1)
    with pytest.raises(ValueError, match="byte"):
        compare(tmp_path, scores, counts, budget=999)


def test_per_wav_needs_a_matching_reference_run(tmp_path):
    scores, counts = sample(tmp_path, per=True)
    with pytest.raises(ValueError, match="per-wav"):
        compare(tmp_path, scores, counts)
    old = [dict(r, package_sha256="b" * 64, features="batch") for r in scores]
    with pytest.raises(ValueError, match="feature"):
        compare(tmp_path, scores, counts, against=write(tmp_path / "older", old))
    old = [dict(r, features="per-wav") for r in old]
    result = compare(tmp_path, scores, counts, against=write(tmp_path / "older", old))
    assert result["baseline"] == "b" * 64 and result["all"]["saved_points_95"] == [0, 0]


def test_same_package_with_different_compiled_assets(tmp_path):
    scores, counts = sample(tmp_path)
    for r in scores + counts:
        r.update(cache_sha256="c" * 64, cache_bytes=5000)
    assert compare(tmp_path, scores, counts)["cache_bytes"] == 5000
    for r in counts:
        r["cache_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="Histogram"):
        compare(tmp_path, scores, counts)


@pytest.mark.parametrize(
    "error", ["mixed", "missing", "wrong", "repeated", "impossible", "pooled", "reference"]
)
def test_reject_inconsistent_evidence(tmp_path, error):
    scores, counts = sample(tmp_path)
    if error == "mixed":
        counts[0]["package_sha256"] = "1" * 64
    elif error == "missing":
        scores.pop()
    elif error == "wrong":
        counts[0]["errors"] += 1
    elif error == "repeated":
        counts.append(counts[-1])
    elif error == "impossible":
        scores[1]["recognized"] = 100
    elif error == "pooled":
        counts[1]["protocol"] = "offline-speaker"
    else:
        scores[0]["reference"] += 1
    with pytest.raises(ValueError):
        compare(tmp_path, scores, counts)
