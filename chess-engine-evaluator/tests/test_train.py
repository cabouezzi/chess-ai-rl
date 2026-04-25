from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import torch

from chess_engine_evaluator.game import GameSnapshot
from chess_engine_evaluator.policy import ChessRLPolicy, PolicyValueOutput
from chess_engine_evaluator.stockfish_env import GameOutcome, PositionSnapshot
from train import (
    build_examples_from_trajectory,
    learning_rate_for_game_count,
    record_self_play_step,
    run_training_update,
    save_checkpoint,
    split_game_counts,
)


def build_game_snapshot(
    position_history: tuple[PositionSnapshot, ...],
    legal_moves: tuple[str, ...],
) -> GameSnapshot:
    return GameSnapshot(
        position_history=position_history,
        legal_moves=legal_moves,
        move_history=(),
        ply_count=max(len(position_history) - 1, 0),
        outcome=None,
    )


class TrainHelpersTest(unittest.TestCase):
    def test_learning_rate_schedule_uses_game_count_thresholds(self) -> None:
        self.assertEqual(learning_rate_for_game_count(0), 0.003)
        self.assertEqual(learning_rate_for_game_count(9_999), 0.003)
        self.assertEqual(learning_rate_for_game_count(10_000), 0.001)
        self.assertEqual(learning_rate_for_game_count(49_999), 0.001)
        self.assertEqual(learning_rate_for_game_count(50_000), 0.0003)

    def test_split_game_counts_distributes_remainder_across_workers(self) -> None:
        self.assertEqual(split_game_counts(5, 2), [3, 2])
        self.assertEqual(split_game_counts(5, 3), [2, 2, 1])
        self.assertEqual(split_game_counts(2, 4), [1, 1, 0, 0])

    def test_record_self_play_step_copies_inputs(self) -> None:
        snapshot = PositionSnapshot(
            fen="8/8/8/8/8/8/P7/8 w - - 0 1",
            repetition_key="8/8/8/8/8/8/P7/8 w - -",
            halfmove_clock=0,
            side_to_move="white",
            in_check=False,
        )
        game_snapshot = build_game_snapshot((snapshot,), ("a2a3", "a2a4"))
        prediction = PolicyValueOutput(policy={"a2a3": 0.25, "a2a4": 0.75}, value=0.5)

        recorded = record_self_play_step(game_snapshot, prediction)
        prediction.policy["a2a3"] = 1.0

        self.assertEqual(recorded.snapshot_history, [snapshot])
        self.assertEqual(recorded.legal_moves, ["a2a3", "a2a4"])
        self.assertEqual(recorded.prediction.policy, {"a2a3": 0.25, "a2a4": 0.75})
        self.assertEqual(recorded.prediction.value, 0.5)

    def test_build_examples_from_trajectory_creates_dense_policy_targets_and_outcome_values(self) -> None:
        model = ChessRLPolicy()

        white_snapshot = PositionSnapshot(
            fen="8/8/8/8/8/8/4P3/8 w - - 0 1",
            repetition_key="8/8/8/8/8/8/4P3/8 w - -",
            halfmove_clock=0,
            side_to_move="white",
            in_check=False,
        )
        black_snapshot = PositionSnapshot(
            fen="8/4p3/8/8/8/8/8/8 b - - 0 1",
            repetition_key="8/4p3/8/8/8/8/8/8 b - -",
            halfmove_clock=0,
            side_to_move="black",
            in_check=False,
        )

        trajectory = [
            record_self_play_step(
                build_game_snapshot((white_snapshot,), ("e2e3", "e2e4")),
                PolicyValueOutput(policy={"e2e3": 0.25, "e2e4": 0.75}, value=0.1),
            ),
            record_self_play_step(
                build_game_snapshot((white_snapshot, black_snapshot), ("e7e5",)),
                PolicyValueOutput(policy={"e7e5": 1.0}, value=-0.1),
            ),
        ]

        examples = build_examples_from_trajectory(
            trajectory,
            GameOutcome(result="white_win", reason="checkmate", winner="white"),
            model,
        )

        action_space = model.decoder.action_space
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0].snapshot_history, (white_snapshot,))
        self.assertEqual(examples[1].snapshot_history, (white_snapshot, black_snapshot))
        self.assertEqual(len(examples[0].target_policy), 64 * 73)
        self.assertEqual(examples[0].target_policy[action_space.move_to_index["e2e3"]], 0.25)
        self.assertEqual(examples[0].target_policy[action_space.move_to_index["e2e4"]], 0.75)
        self.assertEqual(examples[0].target_value, 1.0)
        self.assertEqual(examples[1].target_policy[action_space.move_to_index["e7e5"]], 1.0)
        self.assertEqual(examples[1].target_value, -1.0)

    def test_run_training_update_changes_network_parameters_and_returns_finite_losses(self) -> None:
        model = ChessRLPolicy()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        white_snapshot = PositionSnapshot(
            fen="8/8/8/8/8/8/4P3/8 w - - 0 1",
            repetition_key="8/8/8/8/8/8/4P3/8 w - -",
            halfmove_clock=0,
            side_to_move="white",
            in_check=False,
        )
        trajectory = [
            record_self_play_step(
                build_game_snapshot((white_snapshot,), ("e2e3", "e2e4")),
                PolicyValueOutput(policy={"e2e3": 0.25, "e2e4": 0.75}, value=0.1),
            )
        ]
        batch = build_examples_from_trajectory(
            trajectory,
            GameOutcome(result="white_win", reason="checkmate", winner="white"),
            model,
        )

        before = [parameter.detach().clone() for parameter in model.network.parameters()]
        loss = run_training_update(model, optimizer, batch)
        after = list(model.network.parameters())

        self.assertTrue(math.isfinite(loss.total))
        self.assertTrue(math.isfinite(loss.policy))
        self.assertTrue(math.isfinite(loss.value))
        self.assertTrue(any(not torch.equal(old, new.detach()) for old, new in zip(before, after)))

    def test_save_checkpoint_writes_weights_and_game_move_histories(self) -> None:
        model = ChessRLPolicy()

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path, games_path = save_checkpoint(
                model,
                Path(temp_dir),
                10,
                [
                    ("e2e4", "e7e5", "g1f3"),
                    ("d2d4", "d7d5"),
                ],
                12.3456,
            )

            self.assertEqual(checkpoint_path.name, "checkpoint-10.pt")
            self.assertEqual(games_path.name, "checkpoint-10.pgn")
            self.assertTrue(checkpoint_path.exists())
            self.assertEqual(
                games_path.read_text(encoding="utf-8"),
                "12.346\ne2e4 e7e5 g1f3\nd2d4 d7d5\n",
            )


if __name__ == "__main__":
    unittest.main()
