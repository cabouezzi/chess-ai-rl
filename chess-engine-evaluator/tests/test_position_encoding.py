from __future__ import annotations

import unittest

from chess_engine_evaluator.game import GameSnapshot
from chess_engine_evaluator.policy import ChessRLPolicy, PositionEncoder
from chess_engine_evaluator.stockfish_env import PositionSnapshot

try:
    import torch
except ModuleNotFoundError:
    torch = None


class PositionEncodingTest(unittest.TestCase):
    def test_encode_single_position_builds_eighteen_planes(self) -> None:
        snapshot = PositionSnapshot(
            fen="8/8/8/3P4/8/8/4p3/8 w Kq e3 0 1",
            repetition_key="8/8/8/3P4/8/8/4p3/8 w Kq e3",
            halfmove_clock=0,
            side_to_move="white",
            in_check=False,
        )

        planes = PositionEncoder()._encode_single_position(snapshot)

        self.assertEqual(len(planes), 18)
        for plane in planes:
            self.assertEqual(len(plane), 8)
            for row in plane:
                self.assertEqual(len(row), 8)

    def test_encode_single_position_uses_expected_plane_order(self) -> None:
        snapshot = PositionSnapshot(
            fen="8/8/8/3P4/8/8/4p3/8 w Kq e3 0 1",
            repetition_key="8/8/8/3P4/8/8/4p3/8 w Kq e3",
            halfmove_clock=0,
            side_to_move="white",
            in_check=False,
        )

        planes = PositionEncoder()._encode_single_position(snapshot)

        white_pawn_plane = planes[0]
        black_pawn_plane = planes[6]
        side_to_move_plane = planes[12]
        white_kingside_plane = planes[13]
        white_queenside_plane = planes[14]
        black_kingside_plane = planes[15]
        black_queenside_plane = planes[16]
        en_passant_plane = planes[17]

        self.assertEqual(white_pawn_plane[4][3], 1.0)
        self.assertEqual(sum(sum(row) for row in white_pawn_plane), 1.0)
        self.assertEqual(black_pawn_plane[1][4], 1.0)
        self.assertEqual(sum(sum(row) for row in black_pawn_plane), 1.0)

        self.assertTrue(all(value == 1.0 for row in side_to_move_plane for value in row))
        self.assertTrue(all(value == 1.0 for row in white_kingside_plane for value in row))
        self.assertTrue(all(value == 0.0 for row in white_queenside_plane for value in row))
        self.assertTrue(all(value == 0.0 for row in black_kingside_plane for value in row))
        self.assertTrue(all(value == 1.0 for row in black_queenside_plane for value in row))
        self.assertEqual(en_passant_plane[2][4], 1.0)
        self.assertEqual(sum(sum(row) for row in en_passant_plane), 1.0)

    @unittest.skipUnless(torch is not None, "PyTorch is not installed in this interpreter.")
    def test_encoder_returns_seventy_three_by_eight_by_eight_with_broadcast_ply_plane(self) -> None:
        earliest = PositionSnapshot(
            fen="8/8/8/8/8/8/P7/8 w - - 0 1",
            repetition_key="8/8/8/8/8/8/P7/8 w - -",
            halfmove_clock=0,
            side_to_move="white",
            in_check=False,
        )
        latest = PositionSnapshot(
            fen="8/8/8/8/8/8/8/7p b - - 0 7",
            repetition_key="8/8/8/8/8/8/8/7p b - -",
            halfmove_clock=0,
            side_to_move="black",
            in_check=False,
        )

        encoded = PositionEncoder().encode_position_history([earliest, latest])

        self.assertEqual(tuple(encoded.shape), (73, 8, 8))
        self.assertEqual(float(encoded[0][1][0].item()), 1.0)
        self.assertEqual(float(encoded[60][0][7].item()), 1.0)
        self.assertTrue(torch.all(encoded[-1] == 2.0).item())

    @unittest.skipUnless(torch is not None, "PyTorch is not installed in this interpreter.")
    def test_policy_evaluate_returns_only_legal_moves(self) -> None:
        snapshot = PositionSnapshot(
            fen="8/8/8/3P4/8/8/4p3/8 w Kq e3 0 1",
            repetition_key="8/8/8/3P4/8/8/4p3/8 w Kq e3",
            halfmove_clock=0,
            side_to_move="white",
            in_check=False,
        )
        game_snapshot = GameSnapshot(
            position_history=(snapshot,),
            legal_moves=("d5d6", "d5e6"),
            move_history=(),
            ply_count=0,
            outcome=None,
        )
        policy = ChessRLPolicy()

        output = policy.evaluate(game_snapshot)

        self.assertEqual(set(output.policy), {"d5d6", "d5e6"})
        self.assertAlmostEqual(sum(output.policy.values()), 1.0, places=5)

    @unittest.skipUnless(torch is not None, "PyTorch is not installed in this interpreter.")
    def test_forward_returns_full_policy_logits_and_scalar_value(self) -> None:
        model = ChessRLPolicy()
        input_batch = torch.zeros((1, 73, 8, 8), dtype=torch.float32)

        policy_logits, value = model.forward(input_batch)

        self.assertEqual(tuple(policy_logits.shape), (1, 64 * 73))
        self.assertEqual(tuple(value.shape), (1, 1))


if __name__ == "__main__":
    unittest.main()
