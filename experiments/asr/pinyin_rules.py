"""Mandarin dictionary readings and simple, phrase-local tone rules. No fitting.

Source: mozillazg/pinyin-data 0.16.2 (MIT), pinned by pronounce.SOURCES.
https://github.com/mozillazg/pinyin-data/tree/5294a278fbb187bd8fe966b7e83151e0416f22b3
"""

import re
import unicodedata
from hashlib import sha256
from itertools import pairwise

from experiments.asr import pronounce

# Written by hand. Each token pairs one character with one numbered reading.
_READINGS = """
零ling2 〇ling2 一yi1 二er4 三san1 四si4 五wu3 六liu4 七qi1 八ba1 九jiu3 十shi2
百bai3 千qian1 万wan4 亿yi4 两liang3 第di4 点dian3 分fen1 半ban4 个ge4 次ci4
年nian2 月yue4 日ri4 时shi2 刻ke4 秒miao3 天tian1 周zhou1 星xing1 期qi1
今jin1 明ming2 昨zuo2 早zao3 晚wan3 上shang4 下xia4 午wu3 前qian2 后hou4
我wo3 你ni3 他ta1 她ta1 它ta1 们men5 这zhe4 那na4 谁shei2 哪na3 什shen2 么me5
怎zen3 样yang4 几ji3 多duo1 少shao3 有you3 没mei2 是shi4 的de5 了le5 在zai4 不bu4
也ye3 都dou1 很hen3 和he2 与yu3 要yao4 会hui4 可ke3 以yi3 能neng2 就jiu4 把ba3
给gei3 从cong2 到dao4 过guo4 着zhe5 来lai2 去qu4 好hao3 对dui4 错cuo4 非fei1
请qing3 谢xie4 再zai4 见jian4 喂wei4 吗ma5 呢ne5 吧ba5 啊a5 呀ya5 得de2
说shuo1 听ting1 看kan4 读du2 写xie3 打da3 电dian4 话hua4 开kai1 关guan1 门men2
灯deng1 车che1 水shui3 吃chi1 喝he1 饭fan4 茶cha2 钱qian2 买mai3 卖mai4 工gong1 作zuo4
人ren2 家jia1 国guo2 中zhong1 本ben3 大da4 学xue2 公gong1 司si1 列lie4 表biao3
政zheng4 府fu3 些xie1 发fa1 展zhan3 奥ao4 地di4 利li4 院yuan4 朋peng2 友you3 安an1
文wen2 普pu3 通tong1 语yu3 言yan2 声sheng1 音yin1 脑nao3 手shou3 机ji1 问wen4 题ti2
男nan2 女nv3 子zi3 儿er2 爸ba4 妈ma1 老lao3 师shi1 生sheng1 小xiao3 心xin1 爱ai4
走zou3 路lu4 左zuo3 右you4 东dong1 南nan2 西xi1 北bei3 里li3 外wai4 远yuan3 近jin4
风feng1 雨yu3 雪xue3 云yun2 空kong1 气qi4 冷leng3 热re4 白bai2 红hong2 绿lv4 蓝lan2
花hua1 黄huang2 光guang1 窗chuang1 床chuang2 快kuai4 慢man4 春chun1 秋qiu1 冬dong1
"""


def manual() -> dict[str, str]:
    """Return a fresh copy of the built-in lexicon. No dictionary files are needed."""
    return {pair[0]: pair[1:] for pair in _READINGS.split()}


CORE = "".join(manual())


def tone_number(marked: str) -> str:
    """Use 1–4 for marked tones, 5 for neutral, and ASCII v for ü."""
    raw = unicodedata.normalize("NFD", marked.strip().lower())
    raw = raw.replace("u\u0308", "v")
    accents = "\u0304\u0301\u030c\u0300"
    tones = [str(accents.index(c) + 1) for c in raw if c in accents]
    base = "".join(c for c in raw if c not in accents)
    if len(tones) > 1 or not re.fullmatch(r"[a-z]+", base):
        raise ValueError(f"Expected one marked Pinyin syllable: {marked!r}")
    return base + (tones[0] if tones else "5")


def entries() -> dict[str, str]:
    """Read only the first listed pronunciation, without fetching any files."""
    url, expected = pronounce.SOURCES["zh"]
    path = pronounce.CACHE / url.rsplit("/", 1)[1]
    if not path.is_file():
        raise FileNotFoundError(f"Missing pinyin-data. Place {url} at {path}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Pronunciation dictionary SHA-256 mismatch: {path}")
    result = {}
    for line in data.decode().splitlines():
        if line.startswith("U+"):
            code, values = line.removeprefix("U+").split(":", 1)
            first = values.partition("#")[0].partition(",")[0]
            result[chr(int(code, 16))] = tone_number(first)
    return result


def sandhi(syllables: tuple[str, ...], text: str | None = None) -> tuple[str, ...]:
    """Apply local rules within one phrase. Pass matching text to disambiguate 一 and 不.

    Without text, yi1 and bu4 are assumed to be 一 and 不. For a sequence of
    third tones we treat the entire run as one group and keep only the last third.
    """
    if text is not None and len(text) != len(syllables):
        raise ValueError("Expected one character per syllable")
    if any(not re.fullmatch(r"[a-z]+[1-5]", s) for s in syllables):
        raise ValueError("Expected numbered Pinyin syllables")
    out = list(syllables)
    digits = "零〇一二三四五六七八九"
    for i, (s, following) in enumerate(pairwise(syllables)):
        tone = following[-1]
        if s.endswith("3") and tone == "3":
            out[i] = s[:-1] + "2"
        elif s in ("yi1", "bu4"):
            if text is not None:
                if text[i] != ("一" if s == "yi1" else "不"):
                    continue
                if s == "yi1" and ((i and text[i - 1] == "第") or text[i + 1] in digits):
                    continue
                if i and text[i - 1] == text[i + 1]:
                    out[i] = s[:-1] + "5"  # 看一看, 好不好
                    continue
            if tone == "4":
                out[i] = s[:-1] + "2"
            elif s == "yi1" and tone in "123":
                out[i] = "yi4"
    return tuple(out)
