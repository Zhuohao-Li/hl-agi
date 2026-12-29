import pytest

from experiments.asr.homophones import options, pack


class Example:
    def unigram(self, token):
        return {"上": 4, "尚": 6, "商": 5}[token]


def test_reopen_singles_only_and_keep_existing_reading():
    sounds = {ch: ("sh", "ang") for ch in "上尚商"}
    sounds["海"] = ("h", "ai")
    result = options(pack(sounds), Example(), [("上",), ("上", "海"), ("海",)], limit=2)
    assert result == {("上",): [(("上",), 0), (("商",), 8)]}
    assert options(pack(sounds), Example(), [("尚",)], limit=1)[("尚",)][0] == (("尚",), 0)
    with pytest.raises(ValueError):
        pack({"上海": ("sh", "ang", "h", "ai")})


def test_restore_tone_before_recognition():
    from experiments.asr.homophones import expand, tone_index

    blob = pack({ch: ("sh", "ang") for ch in "上尚商"})
    marks = tone_index(blob, {"上": "shang4", "尚": "shang4", "商": "shang1"})
    voice = ("zh", (), ["上"], [(1, 2, 3)], [40])
    expanded, extra = expand(voice, Example(), blob, marks)
    assert expanded[2] == ["上", "商", "尚"] and extra == [1, 4]
    assert expanded[4].tolist() == [40, 48, 56]
    assert voice[2] == ["上"]
