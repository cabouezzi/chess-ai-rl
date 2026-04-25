from __future__ import annotations

import re
import unittest

from chess_engine_evaluator.policy import FixedActionSpace, build_fixed_chess_action_space


UCI_MOVE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][nbrq]?$")


class FixedActionSpaceContractTest(unittest.TestCase):
    def test_flattened_indices_match_the_64_by_73_policy_shape(self) -> None:
        action_space = FixedActionSpace(index_to_move=[""] * (64 * 73), move_to_index={})

        self.assertEqual(len(action_space.index_to_move), 4672)


class BuiltActionSpaceDecodingTest(unittest.TestCase):
    def require_action_space(self) -> FixedActionSpace:
        try:
            return build_fixed_chess_action_space()
        except NotImplementedError as exc:
            self.skipTest(str(exc))

    def test_decoded_moves_are_uci_strings_keyed_by_flattened_indices(self) -> None:
        action_space = self.require_action_space()

        self.assertEqual(len(action_space.index_to_move), 4672)
        decoded_moves = {move for move in action_space.index_to_move if move}
        self.assertTrue(decoded_moves.issubset(set(action_space.move_to_index)))

        for action_index, move in enumerate(action_space.index_to_move):
            if not move:
                continue
            with self.subTest(action_index=action_index, move=move):
                square_index = action_index // 73
                template_index = action_index % 73
                self.assertGreaterEqual(square_index, 0)
                self.assertLess(square_index, 64)
                self.assertGreaterEqual(template_index, 0)
                self.assertLess(template_index, 73)
                self.assertRegex(move, UCI_MOVE_RE)
                canonical_move = action_space.index_to_move[action_space.move_to_index[move]]
                allowed_canonical_moves = {move}
                if len(move) == 4 and f"{move}q" in action_space.move_to_index:
                    allowed_canonical_moves.add(f"{move}q")
                self.assertIn(canonical_move, allowed_canonical_moves)

    def test_representative_moves_round_trip_through_flattened_indices(self) -> None:
        action_space = self.require_action_space()
        representative_moves = [
            "e2e4",
            "g1f3",
            "e1g1",
            "e1c1",
            "a7a8q",
            "a7b8n",
            "h2h1r",
            "b2a1b",
        ]

        for move in representative_moves:
            with self.subTest(move=move):
                action_index = action_space.move_to_index[move]
                self.assertEqual(action_space.index_to_move[action_index], move)

    def test_queen_promotion_templates_also_accept_four_character_uci_aliases(self) -> None:
        action_space = self.require_action_space()

        self.assertIn("e2d1", action_space.move_to_index)
        self.assertEqual(action_space.move_to_index["e2d1"], action_space.move_to_index["e2d1q"])
        self.assertEqual(action_space.move_to_index["a7a8"], action_space.move_to_index["a7a8q"])


if __name__ == "__main__":
    unittest.main()
