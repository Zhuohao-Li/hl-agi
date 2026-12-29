import gzip
import io
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.imagenet import verify


class ImageNetTest(unittest.TestCase):
    def test_fetch_checks_download_and_cache(self):
        with TemporaryDirectory() as tmp, patch.object(verify, "urlopen") as download:
            path = Path(tmp) / "valid.csv.gz"
            digest = sha256(b"valid").hexdigest()
            download.side_effect = [io.BytesIO(b"valid"), io.BytesIO(b"wrong")]
            for _ in range(2):
                self.assertEqual(verify.fetch("valid", path, digest).read_bytes(), b"valid")
            download.assert_called_once_with(f"{verify.BASE}/valid", timeout=60)
            path.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify.fetch("valid", path, digest)
            self.assertEqual(path.read_bytes(), b"corrupted")

    def test_top1_and_top5(self):
        for label, expected in [(0, (True, True)), (4, (False, True)), (5, (False, False))]:
            record = verify.Prediction("test", "hash", label, (0, 1, 2, 3, 4))
            self.assertEqual((record.hit(1), record.hit(5)), expected)

    def test_invalid_archives(self):
        header = "filename,sha256,true_class,pred1,pred2,pred3,pred4,pred5\n"
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "valid.csv.gz"
            for index, last, reason in [
                (2, 4, "Unexpected image"),
                (1, 3, "Invalid prediction"),
                (1, 1000, "Invalid prediction"),
                (1, 4, "50 validation images"),
            ]:
                row = f"ILSVRC2012_val_{index:08d}.JPEG,hash,0,0,1,2,3,{last}\n"
                path.write_bytes(gzip.compress((header + row).encode()))
                with self.assertRaisesRegex(ValueError, reason):
                    verify.read_predictions(path)
