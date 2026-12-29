import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

import pytest

from experiments.asr import confirmation, holdout, sentences


def test_fixed_holdout_disjoint_from_both_earlier_splits():
    items = holdout._manifest()
    assert items == [
        (lang, (4 * i + 1) * total // 400)
        for lang, total in (("zh", 7176), ("en", 2620))
        for i in range(100)
    ]
    assert len(set(items + sentences._manifest() + confirmation._manifest())) == 340
    splits = (sentences, confirmation, holdout)
    assert len({split.CACHE for split in splits}) == 3
    assert len({split.CORPUS_SHA256 for split in splits}) == 3


@pytest.mark.parametrize("earlier", [sentences, confirmation])
def test_reject_overlapping_selection(monkeypatch, earlier):
    first = holdout._manifest()[0]
    monkeypatch.setattr(earlier, "_manifest", lambda: [first])
    with pytest.raises(ValueError, match="overlap"):
        holdout._manifest()


def test_holdout_read_is_offline_and_checks_own_hash(monkeypatch, tmp_path):
    monkeypatch.setattr(holdout, "CACHE", tmp_path)
    monkeypatch.setattr(sentences, "_get", lambda _: pytest.fail("unexpected network access"))
    with pytest.raises(FileNotFoundError, match="asr.holdout"):
        holdout.records()
    monkeypatch.setattr(holdout, "_manifest", list)
    with pytest.raises(ValueError, match="asr.holdout"):
        holdout.records()


def test_audit_id_and_audio_independently(monkeypatch):
    monkeypatch.setattr(sentences, "records", lambda: [(Path("a"), "", "zh", "one")])
    monkeypatch.setattr(confirmation, "records", lambda: [(Path("b"), "", "en", "two")])
    monkeypatch.setattr(holdout, "records", lambda: [(Path("c"), "", "zh", "three")])
    monkeypatch.setattr(sentences, "_pcm_digest", lambda path: path.name)
    holdout.verify_disjoint()
    monkeypatch.setattr(holdout, "records", lambda: [(Path("d"), "", "zh", "one")])
    with pytest.raises(ValueError, match="sample ID"):
        holdout.verify_disjoint()
    monkeypatch.setattr(holdout, "records", lambda: [(Path("c"), "", "zh", "three")])
    monkeypatch.setattr(sentences, "_pcm_digest", lambda path: "same audio")
    with pytest.raises(ValueError, match="audio"):
        holdout.verify_disjoint()


def test_batching_preserves_rows_and_limits_api_calls():
    items = holdout._manifest()
    pages = list(holdout._pages(items))
    assert len(pages) == 75
    assert [item for page in pages for item in page] == items
    assert all(len({lang for lang, _ in page}) == 1 for page in pages)
    assert all(page[-1][1] - page[0][1] < 100 for page in pages)


def test_only_selected_audio_is_requested(tmp_path, monkeypatch):
    items = [("en", 6), ("en", 32)]
    calls = []

    def metadata(url):
        calls.append(parse_qs(urlparse(url).query))
        rows = [{"row_idx": idx, "row": {}} for idx in range(6, 33)]
        _, _, revision, total = sentences.SOURCES["en"]
        return json.dumps({"num_rows_total": total, "rows": rows}).encode(), revision

    selected = []
    monkeypatch.setattr(sentences, "_get", metadata)
    monkeypatch.setattr(
        sentences, "_save_row", lambda _, lang, idx, row: selected.append((lang, idx))
    )
    sentences._fetch_batch(tmp_path, items)
    assert len(calls) == 1
    assert calls[0]["offset"] == ["6"] and calls[0]["length"] == ["27"]
    assert selected == items


def test_throttle_honors_retry_after_and_retries_only_affected_page(tmp_path, monkeypatch):
    calls, delays = [], []

    def fetch(work, page):
        calls.append(page)
        if len(calls) == 2:
            raise HTTPError("test", 429, "slow down", {"Retry-After": "42"}, None)
        for lang, idx in page:
            wav = work / f"{lang}-{idx:04d}.wav"
            wav.write_bytes(b"fixture")
            wav.with_suffix(".json").write_text("{}")

    monkeypatch.setattr(sentences, "_fetch_batch", fetch)
    monkeypatch.setattr(holdout.time, "sleep", delays.append)
    holdout._download(tmp_path, [("zh", 17), ("en", 6)])
    assert calls == [[("zh", 17)], [("en", 6)], [("en", 6)]]
    assert delays == [42]
    assert len(list(tmp_path.iterdir())) == 4
