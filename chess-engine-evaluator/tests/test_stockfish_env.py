from __future__ import annotations

import datetime as dt
import shutil
import unittest

import random

from chess_engine_evaluator.game import GameSnapshot, PolicyAgent
from chess_engine_evaluator.policy import RandomPolicyValueModel
from main import build_log_path, render_board, render_move_history
from chess_engine_evaluator.stockfish_env import (
    GameOutcome,
    StockfishEnvironment,
    build_snapshot,
    halfmove_clock_from_fen,
    normalize_repetition_key,
    parse_fen,
    parse_legal_moves,
)


STARTPOS_PERFT_OUTPUT = """\
info string Available processors: 0-7
a2a3: 1
b2b3: 1
c2c3: 1
d2d3: 1
e2e3: 1
f2f3: 1
g2g3: 1
h2h3: 1
a2a4: 1
b2b4: 1
c2c4: 1
d2d4: 1
e2e4: 1
f2f4: 1
g2g4: 1
h2h4: 1
b1a3: 1
b1c3: 1
g1f3: 1
g1h3: 1

Nodes searched: 20
"""


MATE_INSPECTION_OUTPUT = """\
Fen: 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1
Key: F75BC7250AABE88E
Checkers: g7
"""


class ParseHelpersTest(unittest.TestCase):
    def test_build_log_path_uses_game_prefix_and_iso_date(self) -> None:
        path = build_log_path(now=dt.datetime(2026, 4, 22, 9, 30, 0))
        self.assertEqual(path.name, "game-2026-04-22.txt")

    def test_render_board_uses_piece_letters_and_bullet_empty_squares(self) -> None:
        fen = "8/8/2N5/8/8/8/5n2/8 w - - 0 1"
        self.assertEqual(
            render_board(fen),
            "\n".join(
                [
                    "• • • • • • • •",
                    "• • • • • • • •",
                    "• • N • • • • •",
                    "• • • • • • • •",
                    "• • • • • • • •",
                    "• • • • • • • •",
                    "• • • • • n • •",
                    "• • • • • • • •",
                ]
            ),
        )

    def test_render_move_history_joins_uci_moves_in_order(self) -> None:
        self.assertEqual(render_move_history(["e2e4", "e7e5", "g1f3"]), "e2e4 e7e5 g1f3")

    def test_parse_legal_moves_extracts_root_moves(self) -> None:
        self.assertEqual(len(parse_legal_moves(STARTPOS_PERFT_OUTPUT)), 20)
        self.assertIn("e2e4", parse_legal_moves(STARTPOS_PERFT_OUTPUT))
        self.assertIn("g1f3", parse_legal_moves(STARTPOS_PERFT_OUTPUT))

    def test_parse_fen_and_halfmove_clock(self) -> None:
        fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
        output = f"Fen: {fen}\nKey: anything\nCheckers: h4\n"

        self.assertEqual(parse_fen(output), fen)
        self.assertEqual(halfmove_clock_from_fen(fen), 1)

    def test_normalize_repetition_key_uses_fen_fields_one_through_four(self) -> None:
        fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
        self.assertEqual(
            normalize_repetition_key(fen),
            "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq -",
        )

    def test_build_snapshot_marks_in_check(self) -> None:
        snapshot = build_snapshot(MATE_INSPECTION_OUTPUT)
        self.assertTrue(snapshot.in_check)
        self.assertEqual(snapshot.side_to_move, "black")
        self.assertEqual(snapshot.halfmove_clock, 0)


@unittest.skipUnless(shutil.which("stockfish"), "stockfish binary not available")
class StockfishEnvironmentTest(unittest.TestCase):
    def test_checkmate_terminal_classification(self) -> None:
        with StockfishEnvironment() as environment:
            environment._history = ["f2f3", "e7e5", "g2g4", "d8h4"]
            environment._sync_position()
            environment._repetitions.clear()
            environment._repetitions[normalize_repetition_key(environment.fen())] = 1

            outcome = environment.outcome()

        self.assertEqual(
            outcome,
            GameOutcome(result="black_win", reason="checkmate", winner="black"),
        )

    def test_stalemate_terminal_classification(self) -> None:
        with StockfishEnvironment() as environment:
            environment._command_output("position fen 7k/5Q2/7K/8/8/8/8/8 b - - 0 1")
            environment._repetitions.clear()
            environment._repetitions[normalize_repetition_key(environment.fen())] = 1

            outcome = environment.outcome()

        self.assertEqual(outcome, GameOutcome(result="draw", reason="stalemate", winner=None))

    def test_threefold_repetition_terminal_classification(self) -> None:
        with StockfishEnvironment() as environment:
            environment.reset()
            for move in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"]:
                environment.push(move)

            outcome = environment.outcome()

        self.assertEqual(outcome, GameOutcome(result="draw", reason="threefold_repetition", winner=None))

    def test_fifty_move_rule_terminal_classification(self) -> None:
        with StockfishEnvironment() as environment:
            environment._command_output("position fen 8/8/8/8/8/8/8/K6k w - - 100 1")
            environment._repetitions.clear()
            environment._repetitions[normalize_repetition_key(environment.fen())] = 1

            outcome = environment.outcome()

        self.assertEqual(outcome, GameOutcome(result="draw", reason="fifty_move_rule", winner=None))

    def test_random_self_play_game_terminates(self) -> None:
        model = RandomPolicyValueModel()
        white_agent = PolicyAgent(model, random.Random(1))
        black_agent = PolicyAgent(model, random.Random(2))

        with StockfishEnvironment() as environment:
            snapshot = environment.reset()
            snapshot_history = [snapshot]
            plies = 0

            while True:
                outcome = environment.outcome()
                if outcome is not None:
                    break

                legal_moves = environment.legal_moves()
                legal_set = set(legal_moves)
                active_agent = white_agent if snapshot.side_to_move == "white" else black_agent
                game_snapshot = GameSnapshot(
                    position_history=tuple(snapshot_history),
                    legal_moves=tuple(legal_moves),
                    move_history=tuple(environment.move_history()),
                    ply_count=len(environment.move_history()),
                    outcome=outcome,
                )
                chosen_move, _ = active_agent.choose_move_with_prediction(game_snapshot)
                self.assertIn(chosen_move, legal_set)

                snapshot = environment.push(chosen_move)
                snapshot_history.append(snapshot)
                plies += 1
                self.assertLessEqual(plies, 500)

        self.assertIsNotNone(outcome)


if __name__ == "__main__":
    unittest.main()
