from __future__ import annotations

import random
import unittest
from unittest import mock

from chess_engine_evaluator.game import GameSnapshot, HumanGameAgent, MoveSelectionPolicy, PolicyAgent
from chess_engine_evaluator.policy import PolicyValueOutput
from chess_engine_evaluator.stockfish_env import PositionSnapshot


def build_snapshot(legal_moves: tuple[str, ...]) -> GameSnapshot:
    position = PositionSnapshot(
        fen="8/8/8/8/8/8/8/8 w - - 0 1",
        repetition_key="8/8/8/8/8/8/8/8 w - -",
        halfmove_clock=0,
        side_to_move="white",
        in_check=False,
    )
    return GameSnapshot(
        position_history=(position,),
        legal_moves=legal_moves,
        move_history=(),
        ply_count=0,
        outcome=None,
    )


class StubPolicyModel:
    def __init__(self, policy: dict[str, float], value: float = 0.0) -> None:
        self._output = PolicyValueOutput(policy=policy, value=value)

    def evaluate(self, snapshot):  # type: ignore[no-untyped-def]
        del snapshot
        return self._output


class PolicyAgentTest(unittest.TestCase):
    def test_weighted_policy_samples_from_model_distribution(self) -> None:
        model = StubPolicyModel(policy={"e2e4": 0.0, "d2d4": 1.0})
        agent = PolicyAgent(model, rng=random.Random(1), move_policy=MoveSelectionPolicy.weighted())

        move, prediction = agent.choose_move_with_prediction(build_snapshot(("e2e4", "d2d4")))

        self.assertEqual(move, "d2d4")
        self.assertEqual(prediction.policy["d2d4"], 1.0)

    def test_greedy_policy_chooses_highest_probability_move(self) -> None:
        model = StubPolicyModel(policy={"e2e4": 0.4, "d2d4": 0.6})
        agent = PolicyAgent(model, rng=random.Random(1), move_policy=MoveSelectionPolicy.greedy())

        move = agent.choose_move(build_snapshot(("e2e4", "d2d4")))

        self.assertEqual(move, "d2d4")

    def test_greedy_policy_validates_epsilon(self) -> None:
        with self.assertRaises(ValueError):
            MoveSelectionPolicy.greedy(epsilon=1.5)

    def test_human_agent_reads_uci_move_from_input(self) -> None:
        agent = HumanGameAgent()

        with mock.patch("builtins.input", return_value="e2e4"):
            move = agent.choose_move(build_snapshot(("e2e4",)))

        self.assertEqual(move, "e2e4")


if __name__ == "__main__":
    unittest.main()
