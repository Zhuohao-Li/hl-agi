from experiments.asr import arpabet


def test_handwritten_digits_and_commands_match_without_a_dictionary(tmp_path, monkeypatch):
    monkeypatch.setattr(arpabet, "CMUDICT", tmp_path / "missing.dict")
    expected = {
        "0": ("Z", "IH", "R", "OW"),
        "1": ("W", "AH", "N"),
        "2": ("T", "UW"),
        "3": ("TH", "R", "IY"),
        "4": ("F", "AO", "R"),
        "5": ("F", "AY", "V"),
        "6": ("S", "IH", "K", "S"),
        "7": ("S", "EH", "V", "AH", "N"),
        "8": ("EY", "T"),
        "9": ("N", "AY", "N"),
    }
    assert arpabet.digits() == expected
    names = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
    lexicon = arpabet.manual()
    assert [lexicon[word] for word in names] == list(expected.values())
    assert arpabet.lookup(iter(["STOP", "three", "3"])) == {
        "STOP": ("S", "T", "AA", "P"),
        "three": expected["3"],
        "3": expected["3"],
    }
    assert not list(tmp_path.iterdir())


def test_missing_dictionary_falls_back_to_spelling_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(arpabet, "CMUDICT", tmp_path / "missing.dict")
    assert arpabet.lookup(["box", "night", "QUACK", "phone", "knife", "fiction", "", "#"]) == {
        "box": ("B", "AA", "K", "S"),
        "night": ("N", "AY", "T"),
        "QUACK": ("K", "W", "AE", "K"),
        "phone": ("F", "OW", "N"),
        "knife": ("N", "AY", "F"),
        "fiction": ("F", "IH", "K", "SH", "AH", "N"),
    }


def test_dictionary_only_supplements_manual_words(tmp_path, monkeypatch):
    path = tmp_path / "cmudict.dict"
    path.write_text(
        "one OW1\nbook B UH1 K # noun\nbook(2) B UW1 K\ncan't K AE1 N T\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(arpabet, "CMUDICT", path)
    result = arpabet.lookup(["One", "BOOK", "book", "can’t", "blim"])
    assert result["One"] == ("W", "AH", "N")
    assert result["BOOK"] == result["book"] == ("B", "UH", "K")
    assert result["can’t"] == ("K", "AE", "N", "T")
    assert result["blim"] == ("B", "L", "IH", "M")


def test_explicit_dictionary_opt_out_performs_no_file_probe(monkeypatch):
    # An object without is_file() or open() catches even metadata probes.
    monkeypatch.setattr(arpabet, "CMUDICT", object())
    assert arpabet.lookup(["3", "blim"], use_dictionary=False) == {
        "3": ("TH", "R", "IY"),
        "blim": ("B", "L", "IH", "M"),
    }
