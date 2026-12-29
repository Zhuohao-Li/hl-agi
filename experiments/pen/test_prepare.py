import io
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import prepare


class PrepareTest(unittest.TestCase):
    def test_pinned_sources(self):
        for name in prepare.FILES:
            url = prepare.source(name)
            self.assertTrue(url.endswith(f"/{prepare.REVISION}/unitree/{name}"))
            self.assertEqual("media.githubusercontent.com" in url, name == "scene.npz")

    def test_verify_download_and_reuse(self):
        with TemporaryDirectory() as tmp, patch.object(prepare, "urlopen") as fetch:
            directory = Path(tmp)
            fetch.return_value = io.BytesIO(b"policy")
            with patch.object(prepare, "FILES", {"test.py": sha256(b"policy").hexdigest()}):
                prepare.prepare(directory)
                prepare.prepare(directory)
                fetch.assert_called_once()
                (directory / "test.py").write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "Missing or modified"):
                    prepare.verify(directory)

    def test_bad_download_never_written(self):
        with TemporaryDirectory() as tmp, patch.object(prepare, "urlopen") as fetch:
            fetch.return_value = io.BytesIO(b"wrong data")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                prepare.prepare(Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()), [])
