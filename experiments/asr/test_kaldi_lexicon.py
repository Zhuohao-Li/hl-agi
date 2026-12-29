"""Small, offline dict fixtures. No speech recordings or external dictionaries."""

import pytest

from experiments.asr import kaldi_lexicon as lex


def _train(root, line):
    train = root / "data/train"
    train.mkdir(parents=True)
    (train / "text").write_text(line + "\n", encoding="utf-8")
    return root / "data/local/dict"


def _read(folder):
    files = {p.name: p.read_text(encoding="utf-8") for p in folder.iterdir()}
    assert all(text.endswith("\n") and "\n\n" not in text for text in files.values())
    assert files.pop("silence_phones.txt") == "SIL\nSPN\n"
    assert files.pop("optional_silence.txt") == "SIL\n"
    entries = files.pop("lexicon.txt").splitlines()
    assert entries == sorted(set(entries))
    table = dict(line.split(" ", 1) for line in entries)
    assert table.pop("<unk>") == "SPN"
    roots = files.pop("nonsilence_phones.txt").splitlines()
    questions = files.pop("extra_questions.txt").splitlines()
    assert not files
    return table, roots, questions


def test_tone_roots_and_text_only_vocabulary(monkeypatch, tmp_path):
    folder = _train(tmp_path, "spk-1 妈 马 绿 一 吗")
    readings = {
        "妈": "ma1",
        "马": "ma3",
        "绿": "lv4",
        "一": "yi1",
        "吗": "ma5",
        "码": "ma3",
        "麻": "ma2",
        "玉": "yu4",
    }
    monkeypatch.setattr(lex.pinyin_rules, "entries", lambda: readings)
    monkeypatch.setattr(lex.mandarin_text, "sentences", lambda: ["码麻玉", "码"])
    assert lex.build("zh", tmp_path) == (5, 7, 7)
    table, roots, questions = _read(folder)
    assert table == {
        "妈": "m a1",
        "马": "m a3",
        "绿": "l v4",
        "一": "i1",
        "吗": "m a5",
        "码": "m a3",
        "玉": "v4",
    }
    assert roots == ["a1 a3 a5", "i1", "l", "m", "v4"]
    assert questions == ["SIL SPN", "a1 i1", "a3", "v4", "a5"]


def test_english_stress_removal_inflection_and_unheard_phones(monkeypatch, tmp_path):
    folder = _train(tmp_path, "spk-1 cat cat's")
    cmu = "cat K AE1 T\naxe AE2 K S\nrich R IH1 CH\n"
    monkeypatch.setattr(lex.pronounce, "_dictionary", lambda lang: cmu)
    monkeypatch.setattr(lex.english_text, "sentences", lambda: ["AXE, rich."])
    assert lex.build("en", tmp_path) == (2, 3, 4)
    table, roots, questions = _read(folder)
    assert table == {"cat": "K AE T", "cat's": "K AE T S", "axe": "AE K S"}
    assert roots == ["AE", "K", "S", "T"]
    assert questions == ["SIL SPN"]


@pytest.mark.parametrize("lang,line", [("en", "spk-1 CAT"), ("zh", "spk-1 苹果"), ("zh", "id")])
def test_requires_tokenized_training_words(tmp_path, lang, line):
    folder = _train(tmp_path, line)
    with pytest.raises(ValueError, match="tokenized"):
        lex.build(lang, tmp_path)
    assert not folder.exists()


def test_missing_training_pronunciation_is_an_error(monkeypatch, tmp_path):
    folder = _train(tmp_path, "spk-1 字")
    monkeypatch.setattr(lex.pinyin_rules, "entries", dict)
    monkeypatch.setattr(lex.mandarin_text, "sentences", list)
    with pytest.raises(ValueError, match="Missing training pronunciations"):
        lex.build("zh", tmp_path)
    assert not folder.exists()
