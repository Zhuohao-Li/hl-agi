import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.go.demo import RIVALS, archive, opening, outcome, summarize


class ArchiveTests(unittest.TestCase):
    def test_corrupt_cache_rejected_before_decompression(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / "6.3-cold.csv.gz").write_bytes(b"not the pinned data")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                archive("6.3", "cold", Path(directory))

    def test_margin_disagreement_is_not_winner_disagreement(self):
        row = {"side": "W", "diff": "-2.5", "peer_diff": "-0.5"}
        self.assertEqual(outcome(row), "win")
        self.assertEqual(outcome(dict(row, side="B")), "loss")
        self.assertEqual(outcome(dict(row, peer_diff="1.5")), "unresolved")
        self.assertEqual(outcome(dict(row, diff="", peer_diff="")), "unresolved")

    def test_openings_by_distance_from_corner(self):
        self.assertEqual(opening(""), "missing")
        for first in [60, 72, 288, 300]:
            self.assertEqual(opening(f"{first} 52"), "4-4")
        self.assertEqual(opening("41 52"), "3-4")

    def test_unfinished_games_count_and_duplicate_seeds_fail(self):
        rows = [
            {
                "rival": rival,
                "seed": seed,
                "side": side,
                "result": "unresolved",
                "moves": "",
                "diff": "",
                "peer_diff": "",
            }
            for rival, seed, side in product(RIVALS, range(256), "BW")
        ]
        rows[0].update(diff="1.5", peer_diff="1.5", result="win", moves="60")
        output = StringIO()
        with redirect_stdout(output):
            summarize(rows)
        self.assertIn("1/512", output.getvalue())
        self.assertIn("unresolved 511", output.getvalue())
        rows[-1] = rows[-2]
        with self.assertRaisesRegex(ValueError, "per seed"):
            summarize(rows)
