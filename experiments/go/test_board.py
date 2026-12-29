import unittest

from experiments.go.board import PASS, area_margin, replay
from experiments.go.demo import verify_all


class BoardTests(unittest.TestCase):
    def test_capture_connected_pair(self):
        board, captures = replay([0, 19, 1, 20, PASS, 2])
        self.assertEqual(captures, {"W": 2, "B": 0})
        self.assertEqual(board[:3], [".", ".", "W"])

    def test_capture_before_suicide_and_no_immediate_recapture(self):
        moves = [1, 0, 180, 20, 181, 38, 19]
        board, captures = replay(moves)
        self.assertEqual(board[0], ".")
        self.assertEqual(captures["B"], 1)
        with self.assertRaisesRegex(ValueError, "superko"):
            replay([*moves, 0])

    def test_forbidden_moves(self):
        cases = [
            ([0, 0], "Invalid point"),
            ([-1], "Invalid point"),
            ([362], "Invalid point"),
            ([PASS, 1, PASS, 19, 0], "Suicide"),
            ([PASS, PASS, 1], "after two passes"),
        ]
        for moves, error in cases:
            with self.subTest(moves=moves), self.assertRaisesRegex(ValueError, error):
                replay(moves)

    def test_area_ignores_shared_space(self):
        # Black encloses just point 0, with two stones to white's one.
        board, _ = replay([1, 360, 19, PASS, PASS])
        self.assertEqual(area_margin(board), -5.5)

    def test_replay_separates_completed_partial_and_empty_records(self):
        finished = {"moves": "1 360 19 361 361", "diff": "-5.5"}
        partial = {"moves": "1 360", "diff": "", "peer_diff": ""}
        empty = dict(partial, moves="")
        counts = verify_all([finished, partial, empty])
        self.assertEqual(counts, {"scored": 1, "partial": 1, "empty": 1})
        bad = dict(finished, diff="2.5", rival="gnu", seed="1", side="B")
        with self.assertRaisesRegex(ValueError, "Area mismatch"):
            verify_all([bad])
