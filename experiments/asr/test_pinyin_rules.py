import re
from hashlib import sha256

import pytest

from experiments.asr import pronounce
from experiments.asr.pinyin_rules import CORE, entries, manual, sandhi, tone_number


@pytest.mark.parametrize(
    ("marked", "numbered"),
    [
        (" pīn ", "pin1"),
        ("YÚ", "yu2"),
        ("nǚ", "nv3"),
        ("lu\u0308\u0300", "lv4"),
        ("ma", "ma5"),
        ("ńg", "ng2"),
        ("ḿ", "m2"),
    ],
)
def test_tone_number(marked, numbered):
    assert tone_number(marked) == numbered


@pytest.mark.parametrize("invalid", ["", "xuéyuàn", "   4", "nǐ hǎo"])
def test_reject_invalid_syllables(invalid):
    with pytest.raises(ValueError):
        tone_number(invalid)


def test_manual_needs_no_files(tmp_path, monkeypatch):
    monkeypatch.setattr(pronounce, "CACHE", tmp_path)
    monkeypatch.setattr(pronounce, "urlopen", lambda *_a, **_kw: pytest.fail("Network access"))
    lexicon = manual()
    assert CORE == "".join(lexicon)
    assert set("零一二三四五六七八九十百千万亿") <= set(CORE)
    assert set("日本大学公司可能列表政府一些发展奥地利学院") <= set(CORE)
    assert all(re.fullmatch(r"[a-z]+[1-5]", s) for s in lexicon.values())
    lexicon.clear()
    assert manual()["女"] == "nv3"


def test_entries_read_only_a_verified_local_file(tmp_path, monkeypatch):
    monkeypatch.setattr(pronounce, "CACHE", tmp_path)
    monkeypatch.setattr(pronounce, "urlopen", lambda *_a, **_kw: pytest.fail("Network access"))
    content = "# fixture\nU+91CD: zhòng,chóng  # 重\nU+5973: nǚ  # 女\n".encode()
    source = ("https://example.test/pinyin.txt", sha256(content).hexdigest())
    monkeypatch.setitem(pronounce.SOURCES, "zh", source)
    with pytest.raises(FileNotFoundError, match="pinyin.txt"):
        entries()
    path = tmp_path / "pinyin.txt"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        entries()
    path.write_bytes(content)
    assert entries() == {"重": "zhong4", "女": "nv3"}


@pytest.mark.parametrize(
    ("text", "input_pinyin", "expected"),
    [
        (None, "", ""),
        (None, "yi1", "yi1"),
        (None, "ni3 hao3", "ni2 hao3"),
        (None, "wo3 hen3 hao3 ma5", "wo2 hen2 hao3 ma5"),
        (None, "yi1 ge4", "yi2 ge4"),
        (None, "bu4 yong4", "bu2 yong4"),
        ("一年", "yi1 nian2", "yi4 nian2"),
        ("一早", "yi1 zao3", "yi4 zao3"),
        ("一些", "yi1 xie1", "yi4 xie1"),
        ("不好", "bu4 hao3", "bu4 hao3"),
        ("第一名", "di4 yi1 ming2", "di4 yi1 ming2"),
        ("一二三", "yi1 er4 san1", "yi1 er4 san1"),
        ("二一二", "er4 yi1 er4", "er4 yi1 er4"),
        ("看一看", "kan4 yi1 kan4", "kan4 yi5 kan4"),
        ("好不好", "hao3 bu4 hao3", "hao3 bu5 hao3"),
        ("衣柜", "yi1 gui4", "yi1 gui4"),
        ("步道", "bu4 dao4", "bu4 dao4"),
    ],
)
def test_phrase_sandhi(text, input_pinyin, expected):
    assert sandhi(tuple(input_pinyin.split()), text) == tuple(expected.split())


def test_sandhi_validates_alignment_and_notation():
    with pytest.raises(ValueError, match="character"):
        sandhi(("ni3",), "你好")
    with pytest.raises(ValueError, match="numbered"):
        sandhi(("nǐ", "hao3"))
