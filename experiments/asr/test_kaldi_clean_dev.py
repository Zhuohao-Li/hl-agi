import pytest

from experiments.asr import kaldi_clean_dev as dev


def test_partition_is_disjoint_and_stratified_by_reader():
    keys = [f"{r}-112-{n:04}" for r in [5, 6, 7] for n in range(21)]
    used = set(keys[::21])
    parts = dev.partition(keys, used)
    assert parts == dev.partition(keys[::-1], used)
    assert [len(part) for part in parts.values()] == [3, 12, 18, 30]
    assert sorted(k for part in parts.values() for k in part) == sorted(keys)
    assert set(parts["practice"]) == used
    for part in parts.values():
        assert {k.split("-")[0] for k in part} == {"5", "6", "7"}
    with pytest.raises(ValueError, match="Duplicate"):
        dev.partition(keys + keys[:1], used)
    with pytest.raises(ValueError, match="missing"):
        dev.partition(keys[1:], used)


def test_previous_samples_are_fixed():
    assert {k: len(v) for k, v in dev.practice_groups().items()} == {
        "confirm": 120,
        "validation": 36,
        "arbiter": 240,
        "reserve": 240,
    }
    keys = sorted(dev._used())
    assert len(keys) == 636
    assert dev.check_ids("practice", keys).splitlines() == keys
    with pytest.raises(ValueError, match="Changed"):
        dev.check_ids("practice", keys[::-1])
    assert sum(n for n, _, _ in dev.SPLITS.values()) == 2703
    assert sum(w for _, w, _ in dev.SPLITS.values()) == 54402
