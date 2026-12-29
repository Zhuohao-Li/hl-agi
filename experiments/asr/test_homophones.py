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
