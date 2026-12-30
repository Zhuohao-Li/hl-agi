from hashlib import sha256

import pytest

from experiments.asr import kaldi_train_lexicon as lex


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "lexicon.txt").write_text("<unk> SPN\nthe DH AH\nold OW L D\na AH\n")
    (seed / "nonsilence_phones.txt").write_text("AH\nDH\nIY\nOW\nL\nD\nEY\nW\n")
    (seed / "silence_phones.txt").write_text("SIL\nSPN\n")
    (seed / "optional_silence.txt").write_text("SIL\n")
    (seed / "extra_questions.txt").write_text("")
    train = tmp_path / "text"
    train.write_text("u1 the a low wee\nu2 the owl\n")
    source = tmp_path / "libri"
    source.write_text("THE DH IY1\nA AH0\nLOW L AH0\nWEE W IY1\nUNUSED AH0\n")
    monkeypatch.setattr(lex.small_lex, "SHA256", sha256(source.read_bytes()).hexdigest())
    cmu = "the DH IY0\nthe(2) DH IY1\na EY1\nlow L OW1\nwee W XX1\n"
    monkeypatch.setattr(lex.pronounce, "_dictionary", lambda _: cmu)
    monkeypatch.setattr(lex.g2p, "supplement_english", lambda words: {w: ("L",) for w in words})
    return train, seed, source, tmp_path / "output"


def test_keeps_seed_and_supplements_only_training_words(inputs):
    _, seed, _, output = inputs
    assert lex.build(*inputs) == {
        "tokens": 6,
        "types": 5,
        "seed": 4,
        "cmu": 1,
        "libri": 1,
        "guessed": 1,
        "variants": 1,
        "variant_tokens": 2,
    }
    assert (output / "lexiconp.txt").read_text().splitlines() == [
        "<unk> 1.0 SPN",
        "a 1.0 AH",
        "low 1.0 L OW",
        "old 1.0 OW L D",
        "owl 1.0 L",
        "the 0.75 DH AH",
        "the 0.25 DH IY",
        "wee 1.0 W IY",
    ]
    for path in seed.glob("*.txt"):
        if path.name != "lexicon.txt":
            assert (output / path.name).read_bytes() == path.read_bytes()
    with pytest.raises(FileExistsError):
        lex.build(*inputs)


@pytest.mark.parametrize("bad", ["", "u\n", "u a\nu b\n", "u ONE\n", "u <unk>\n"])
def test_normalized_training_text_required(inputs, bad):
    inputs[0].write_text(bad)
    with pytest.raises(ValueError):
        lex.build(*inputs)
    assert not inputs[-1].exists()


def test_mismatch_and_invalid_phones_leave_no_output(inputs, monkeypatch):
    _, seed, source, output = inputs
    monkeypatch.setattr(lex.g2p, "supplement_english", lambda _: {"owl": ("BAD",)})
    with pytest.raises(ValueError, match="Invalid phones"):
        lex.build(*inputs)
    source.write_text("WRONG")
    with pytest.raises(ValueError, match="checksum"):
        lex.build(*inputs)
    (seed / "lexicon.txt").write_text("a AH\na EY\n")
    with pytest.raises(ValueError, match="Duplicated"):
        lex.build(*inputs)
    assert not output.exists()
