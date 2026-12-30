"""Exercise the confirm-only diagnostic without Kaldi or evaluation data."""

import gzip
import json
from types import SimpleNamespace

import pytest

from experiments.asr import kaldi_oracle as oracle


@pytest.fixture
def recipe(tmp_path):
    refs = tmp_path / "en/data/confirm/text"
    refs.parent.mkdir(parents=True)
    keys = [f"confirm-en-{i:03d}-{i:06d}" for i in range(120)]
    refs.write_text(f"{keys[0]} cat DOG dog\n" + "".join(f"{k} CAT\n" for k in keys[1:]))
    root = tmp_path / "variants/en/wide/expand"
    for folder in ("exp/sat/graph_direct", "data/lang_fourgram"):
        directory = root / folder
        directory.mkdir(parents=True)
        (directory / "words.txt").write_text("<eps> 0\n<unk> 1\ncat 2\n#0 3\n")
    for lm in ("direct", "fourgram"):
        directory = root / "exp/sat" / f"decode_{lm}_confirm"
        directory.mkdir()
        (directory / "num_jobs").write_text("2")
        for i in range(1, 4):  # stale third shard
            (directory / f"lat.{i}.gz").write_bytes(gzip.compress(f"{lm}{i}".encode()))
    return root, keys


def fake_oracle(keys, calls, fault=None):
    def run(args, *, input, cwd, check, capture_output):
        calls.append(cwd)
        assert check and capture_output and cwd.stat().st_mode & 0o077 == 0
        assert args[0].name == "lattice-oracle" and args[1] == "--wildcard-symbols=3"
        assert args[2:] == ["ark:-", "ark:refs", "ark,t:hyp", "ark,t:err"]
        assert (cwd / "refs").read_text().splitlines()[0] == f"{keys[0]} 2 4 4"
        lm = "direct" if len(calls) == 1 else "fourgram"
        assert input == f"{lm}1{lm}2".encode()
        hyps = {key: "2" for key in reversed(keys)}
        hyps[keys[0]] = "2 1 1"
        errors = {key: 0 for key in keys}
        errors[keys[0]] = 2
        if lm == "fourgram":
            hyps[keys[1]] = "1"
            errors[keys[1]] = 1
        if fault == "missing":
            del hyps[keys[2]]
        if fault == "mismatch":
            errors[keys[0]] = 0
        (cwd / "hyp").write_text("".join(f"{k} {v}\n" for k, v in hyps.items()))
        (cwd / "err").write_text("".join(f"{k} {v}\n" for k, v in errors.items()))
        failed = int(fault == "extra")
        return SimpleNamespace(stderr=f"Scored 120 lattices, {failed} not present in ref.".encode())

    return run


@pytest.mark.parametrize("system", oracle.SYSTEMS)
def test_confirm_aggregates_only(tmp_path, recipe, monkeypatch, system):
    root, keys = recipe
    if system == "deep":
        root.parent.rename(root.parent.with_name("deep"))
    calls = []
    monkeypatch.setattr(oracle.subprocess, "run", fake_oracle(keys, calls))
    report = oracle.diagnose(tmp_path, system)
    assert len(calls) == 2 and not any(p.exists() for p in calls)
    assert report["system"] == system and report["split"] == "confirm"
    assert report["oov_tokens"] == 2 and report["oov_types"] == report["oov_utterances"] == 1
    assert report["utterances"] == 120 and report["words"] == 122
    assert report["direct"] == {"edits": 2, "oracle_wer": 2 / 122, "exact_paths": 119}
    assert report["fourgram"] == {"edits": 3, "oracle_wer": 3 / 122, "exact_paths": 118}
    assert report["changed_distances"] == 1
    assert all(w not in json.dumps(report) for w in (keys[0], "cat", "dog"))


@pytest.mark.parametrize("fault", ["missing", "mismatch", "extra"])
def test_incomplete_or_invalid_scores_discarded(tmp_path, recipe, monkeypatch, fault):
    _, keys = recipe
    calls = []
    monkeypatch.setattr(oracle.subprocess, "run", fake_oracle(keys, calls, fault))
    with pytest.raises(ValueError, match="IDs|disagree"):
        oracle.diagnose(tmp_path)
    assert calls and not calls[0].exists()


def test_only_confirm_and_matching_symbols(tmp_path, recipe):
    root, _ = recipe
    with pytest.raises(SystemExit):
        oracle.main(["--split", "test"])
    with pytest.raises(ValueError, match="wide or deep"):
        oracle.diagnose(tmp_path, "../wide")
    (tmp_path / "en/data/confirm/text").write_text("other cat\n")
    with pytest.raises(ValueError, match="120"):
        oracle.diagnose(tmp_path)
    (root / "data/lang_fourgram/words.txt").write_text("wrong 1\n")
    with pytest.raises(ValueError, match="Incompatible"):
        oracle.diagnose(tmp_path)


@pytest.mark.parametrize(
    "info",
    [
        {"split": "official", "lang": "en"},
        {"split": "confirm", "lang": "zh"},
        {"split": "confirm", "lang": "en", "protocol": "offline-speaker"},
    ],
)
def test_compact_diagnostic_rejects_other_workspaces_before_reading_audio(tmp_path, info):
    (tmp_path / "decode.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="isolated English"):
        oracle.compact(tmp_path, tmp_path)


def test_compact_diagnostic_checks_the_actual_decoder_assets(tmp_path, monkeypatch):
    from experiments.asr import small_eval

    monkeypatch.setattr(small_eval, "_inputs", lambda *args: {"files": {"model": "new"}})
    monkeypatch.setattr(small_eval, "_outputs", lambda *args: {})
    info = {"split": "confirm", "lang": "en", "nj": 4, "files": {"model": "old"}, "results": {}}
    (tmp_path / "decode.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Changed model"):
        oracle.compact(tmp_path, tmp_path)
