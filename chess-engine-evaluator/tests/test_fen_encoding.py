from __future__ import annotations

import unittest

from chess_engine_evaluator.policy import fen_to_piece_plane


class FenEncodingTest(unittest.TestCase):
    def test_piece_plane_uses_a1_as_index_zero(self) -> None:
        plane = fen_to_piece_plane("8/8/8/8/8/8/8/P7 w - - 0 1", "P")

        self.assertEqual(len(plane), 64)
        self.assertEqual(plane[0], 1)
        self.assertEqual(sum(plane), 1)

    def test_piece_plane_uses_a8_as_index_fifty_six(self) -> None:
        plane = fen_to_piece_plane("p7/8/8/8/8/8/8/8 b - - 0 1", "p")

        self.assertEqual(plane[56], 1)
        self.assertEqual(sum(plane), 1)

    def test_piece_plane_marks_multiple_occurrences(self) -> None:
        plane = fen_to_piece_plane("8/8/8/3N4/8/8/5N2/8 w - - 0 1", "N")

        self.assertEqual(plane[35], 1)  # d5
        self.assertEqual(plane[13], 1)  # f2
        self.assertEqual(sum(plane), 2)


if __name__ == "__main__":
    unittest.main()
