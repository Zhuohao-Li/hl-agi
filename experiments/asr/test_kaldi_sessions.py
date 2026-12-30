"""Synthetic checks for the fixed, speaker-balanced session sample."""

import pytest

from experiments.asr.kaldi_sessions import select


def test_filter_before_grouping_and_sample_eight_midpoints_per_speaker():
    # Neither input order nor the Kaldi keys follow the original recording IDs.
    ids = {
        f"u{36 - i:02d}-{speaker}": f"{speaker}-7-{i:04d}"
        for i in reversed(range(37))
        for speaker in ("2", "10")
    }
    excluded = {f"{speaker}-7-{i:04d}" for speaker in ("2", "10") for i in (1, 17)}
    groups = select("en", ids, excluded)
    # 35 available clips give 11 complete triples and two unused clips.
    kept = [i for i in range(37) if i not in (1, 17)]
    assert groups == [
        [f"u{36 - i:02d}-{speaker}" for i in kept[start : start + 3]]
        for speaker in ("10", "2")
        for start in (0, 6, 9, 12, 18, 21, 24, 30)
    ]
    selected = {ids[key] for group in groups for key in group}
    assert len(selected) == 2 * 8 * 3
    assert selected.isdisjoint(excluded)
    assert select("en", dict(reversed(ids.items())), excluded) == groups


def test_midpoints_depend_on_each_speakers_complete_triples():
    ids = {
        f"{s}-{i}": f"BAC009S{s}W{i:04d}"
        for s, n in (("9002", 20), ("9001", 9))
        for i in reversed(range(n))
    }
    assert select("zh", ids, set(), count=2) == [
        ["9001-0", "9001-1", "9001-2"],
        ["9001-6", "9001-7", "9001-8"],
        ["9002-3", "9002-4", "9002-5"],
        ["9002-12", "9002-13", "9002-14"],
    ]


def test_use_all_available_groups_in_lexical_chapter_order():
    ids = {f"u{i}": f"9-{i}-0000" for i in (3, 2, 11, 10, 4, 1)}
    assert select("en", ids, set(), count=2) == [["u1", "u10", "u11"], ["u2", "u3", "u4"]]


@pytest.mark.parametrize("count", [0, -1])
def test_reject_nonpositive_count(count):
    ids = {f"u{i}": f"9-1-{i:04d}" for i in range(24)}
    with pytest.raises(ValueError):
        select("en", ids, set(), count=count)


@pytest.mark.parametrize("excluded", [set(), {"9-1-0024"}])
def test_reject_duplicate_original_id_even_with_enough_unique_clips(excluded):
    ids = {f"u{i}": f"9-1-{i:04d}" for i in range(25)}
    ids["duplicate"] = ids["u24"]
    with pytest.raises(ValueError):
        select("en", ids, excluded)


def test_reject_empty_selection_after_exclusion():
    ids = {f"u{i}": f"9-1-{i:04d}" for i in range(24)}
    with pytest.raises(ValueError):
        select("en", ids, set(ids.values()))


def test_reject_short_speaker_after_exclusion_even_if_total_is_sufficient():
    ids = {f"{s}-{i}": f"{s}-1-{i:04d}" for s, n in ((1, 30), (2, 24)) for i in range(n)}
    with pytest.raises(ValueError):
        select("en", ids, {"2-1-0007"})


@pytest.mark.parametrize("problem", [None, "first", "missing"])
def test_replay_holds_references_until_both_passes_finish(tmp_path, monkeypatch, problem):
    from experiments.asr import kaldi_sessions as sessions

    ids = {f"u{i}": f"9-1-{i:04d}" for i in range(24)}
    monkeypatch.setitem(sessions.SYSTEMS, "en", ("deep", 1))
    monkeypatch.setattr(sessions.kaldi_breakdown, "verify_export", lambda *a, **k: ids)
    monkeypatch.setattr(sessions.kaldi_official, "records", lambda lang: [])
    monkeypatch.setattr(
        sessions.kaldi_breakdown, "partitions", lambda *a: {f"old{i}" for i in range(390)}
    )
    calls = []

    def decode(root, feats, groups, *, lang, fourgram):
        assert lang == "en" and fourgram
        assert feats == tmp_path / "en/data/official/feats.scp"
        calls.append(len(groups))
        hyp = {u: ["hello"] if i == 0 else ["hi"] for g in groups for i, u in enumerate(g)}
        if len(calls) == 2:
            if problem == "first":
                hyp["u0"] = []
            if problem == "missing":
                del hyp["u1"]
        return hyp

    def references(path):
        assert calls == [3, 1] * 8
        return {u: ["HELLO"] for u in ids}

    monkeypatch.setattr(sessions.kaldi_causal, "decode", decode)
    monkeypatch.setattr(sessions.kaldi_score, "_keyed", references)
    if problem:
        with pytest.raises(ValueError, match="first|Incomplete"):
            list(sessions.replay(tmp_path, "en", 1))
    else:
        rows = list(sessions.replay(tmp_path, "en", 1))
        assert [row[2:] for row in rows] == [(1, 1, 0, 0), (2, 1, 0, 1), (3, 1, 0, 1)] * 8
