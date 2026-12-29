import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import run


class ReplayTest(unittest.TestCase):
    def test_paired_scores_and_means(self):
        seeds = range(7, 9)
        results = {
            "standard": {8: (1, 20), 7: (1, 16)},
            "thick": {7: (0, 2), 8: (1, 12)},
            "adjusted": {8: (1, 10), 7: (1, 18)},
        }
        csv_file, summary = io.StringIO(), io.StringIO()
        with redirect_stdout(summary):
            run.report(results, seeds, csv_file)
        self.assertEqual(
            csv_file.getvalue().splitlines()[1:], ["7,1,16,0,2,1,18", "8,1,20,1,12,1,10"]
        )
        self.assertIn("thick: 1/2 (50.00%), 7.00 mean effective turns", summary.getvalue())

    def test_calls_adjusted_policy_with_thicker_pen(self):
        scores = (
            "7   30.74 effective turns  PASS\n8    1.00 effective turns  FAIL\nPassed 1/2 (50.0%)"
        )
        with patch("run.subprocess.check_output", return_value=scores) as invoke:
            case, results = run.evaluate(("adjusted", range(7, 9)))
        self.assertEqual(case, "adjusted")
        self.assertEqual(results, {7: (1, 30.74), 8: (0, 1.0)})
        self.assertEqual(
            invoke.call_args.args[0][3:],
            ["--thick", str(run.CACHE / "365b-thick.py"), "--seed", "7", "--trials", "2"],
        )

    def test_rejects_missing_duplicate_or_invalid_scores(self):
        line = "7   30.74 effective turns  PASS\n"
        for bad in ("", line * 2, line.replace("30.74", "nan"), line.replace("PASS", "MAYBE")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run.parse(bad, range(7, 8))
