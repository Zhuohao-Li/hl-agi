from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from experiments.asr import pronounce


class PronunciationTests(TestCase):
    def test_english_removes_stress_and_ignores_alternates_and_comments(self):
        data = "hello HH AH0 L OW1\nhello(2) HH EH0 L OW1\ncan't K AE1 N T # note\n"
        with patch.object(pronounce, "_dictionary", return_value=data):
            result = pronounce.lexicon(["can't", "hello", "hello(2)", "unknown", "hello"], "en")
        self.assertEqual(result, {"can't": ("K", "AE", "N", "T"), "hello": ("HH", "AH", "L", "OW")})

    def test_mandarin_selects_first_reading_and_preserves_rounded_vowels(self):
        data = "# comment\nU+4E2D: zhōng,zhòng  # 中\nU+884C: xíng,háng  # 行\nU+5973: nǚ\n"
        with patch.object(pronounce, "_dictionary", return_value=data):
            result = pronounce.lexicon(["中", "行", "女", "中文", "。"], "zh")
        self.assertEqual(result, {"中": ("zh", "ong"), "行": ("x", "ing"), "女": ("n", "v")})

    def test_reconstructed_finals(self):
        for pinyin, expected in {
            "àn": ("an",),
            "wǒ": ("uo",),
            "yī": ("i",),
            "yún": ("vn",),
            "yuè": ("ve",),
            "xué": ("x", "ve"),
            "wěi": ("ui",),
            "yǒu": ("iu",),
            "chū": ("ch", "u"),
            "shuǐ": ("sh", "ui"),
            "lù": ("l", "u"),
            "lǜ": ("l", "v"),
        }.items():
            with self.subTest(pinyin=pinyin):
                self.assertEqual(pronounce._mandarin(pinyin), expected)

    def test_empty_and_unsupported_requests_do_not_download(self):
        with patch.object(pronounce, "urlopen") as download:
            self.assertEqual(pronounce.lexicon([], "en"), {})
            with self.assertRaises(ValueError):
                pronounce.lexicon(["一"], "yue")
            download.assert_not_called()

    def test_verify_before_caching_and_on_every_read(self):
        data = b"read R IY1 D\n"
        sources = {"en": ("https://example.org/test.dict", sha256(data).hexdigest())}
        with (
            TemporaryDirectory() as root,
            patch.object(pronounce, "CACHE", Path(root)),
            patch.object(pronounce, "SOURCES", sources),
            patch.object(pronounce, "urlopen", side_effect=[BytesIO(b"bad"), BytesIO(data)]) as get,
        ):
            path = Path(root) / "test.dict"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                pronounce.lexicon(["read"], "en")
            self.assertFalse(path.exists())
            for _ in range(2):
                self.assertEqual(pronounce.lexicon(["read"], "en"), {"read": ("R", "IY", "D")})
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                pronounce.lexicon(["read"], "en")
            self.assertEqual(get.call_count, 2)
