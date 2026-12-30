from hashlib import sha256

import pytest

from experiments.asr import aishell_train
from experiments.asr import mandarin_text as corpus


def test_exclude_all_utterances_of_the_development_speaker():
    assert corpus._keep("BAC009S0722W0001.wav", "文稿")
    for index in (1, 100, 9999):
        assert not corpus._keep(f"BAC009S0723W{index:04}.wav", "文稿")
    with pytest.raises(ValueError, match="Malformed"):
        corpus._keep("missing_speaker.wav", "文稿")
    with pytest.raises(ValueError, match="Malformed"):
        corpus._keep("BAC009S0722W0001.wav", "两行\n文本")


def test_offline_transcripts_keep_repetitions_and_verify_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "CACHE", tmp_path)
    monkeypatch.setattr(aishell_train, "SIZES", (1, 1))
    rows = ["BAC009S0002W0123.wav\t原文\n", "BAC009S0003W0124.wav\t原文\n"]
    data = "".join(rows).encode()
    monkeypatch.setattr(corpus, "SHA256", sha256(data).hexdigest())
    monkeypatch.setattr(corpus, "_fetch", lambda shard: rows[shard].encode())
    with pytest.raises(FileNotFoundError):
        corpus.sentences()
    corpus.prepare()
    assert corpus.sentences() == ["原文", "原文"]
    monkeypatch.setattr(corpus, "_fetch", lambda _: pytest.fail("expected offline cache hit"))
    corpus.prepare()
    (tmp_path / "train.tsv").write_bytes(data.replace(b"S0003", b"S0723"))
    with pytest.raises(ValueError, match="sample IDs"):
        corpus.sentences()
