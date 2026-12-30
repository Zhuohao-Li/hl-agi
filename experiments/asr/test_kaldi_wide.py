import sys

import pytest

from experiments.asr import kaldi_wide as wide
from experiments.asr.kaldi_audit import Inventory


def test_existing_train_speaker_may_add_audio_without_reusing_a_recording(monkeypatch):
    train = Inventory({"u1"}, {"a"}, {"S1"})
    evaluation = Inventory({"u2"}, {"b"}, {"S2"})
    extra = Inventory({"u3"}, {"c"}, {"S1"})
    monkeypatch.setattr(wide.kaldi_audit, "inventory", lambda *args: extra)
    assert wide.check("en", [], train, evaluation) == (1, 1, 1)
    for attr, key in (("pcm", "a"), ("ids", "u1"), ("speakers", "S2"), ("ids", "u2"), ("pcm", "b")):
        getattr(extra, attr).add(key)
        with pytest.raises(ValueError):
            wide.check("en", [], train, evaluation)
        getattr(extra, attr).remove(key)


@pytest.mark.parametrize(
    "lang,args",
    [("en", ["--shards", "8"]), ("zh", []), ("zh", ["--shards", "0"]), ("en", ["--nj", "0"])],
)
def test_reject_ambiguous_training_selection(monkeypatch, lang, args):
    monkeypatch.setattr(sys, "argv", ["wide", lang, "all", *args])
    with pytest.raises(SystemExit):
        wide.main()


@pytest.mark.parametrize(
    "lang,args,name,count",
    [
        ("en", [], "wide", 48000),
        ("zh", ["--shards", "8"], "wide", 36000),
        ("zh", ["--shards", "35"], "corpus", 48000),
    ],
)
def test_resume_does_not_prepare_training_data_again(monkeypatch, lang, args, name, count):
    calls = []
    monkeypatch.setattr(sys, "argv", ["wide", lang, "fit", *args])
    monkeypatch.setattr(wide.kaldi_expand, "fit", lambda *args, **kw: calls.append((args, kw)))
    wide.main()
    assert calls == [
        ((wide.kaldi_expand.BASE, lang, "fit", 9), {"name": name, "more": None, "gaussians": count})
    ]
