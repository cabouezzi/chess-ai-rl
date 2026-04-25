from __future__ import annotations

import random
from typing import Any

from chess_engine_evaluator.game.game_snapshot import GameSnapshot
from chess_engine_evaluator.game.move_selection_policy import MoveSelectionPolicy
from chess_engine_evaluator.policy.policy_value_output import PolicyValueOutput


class PolicyAgent:
    _policy: Any
    _rng: random.Random
    _move_policy: MoveSelectionPolicy

    def __init__(
        self,
        policy,
        rng: random.Random | None = None,
        move_policy: MoveSelectionPolicy | None = None,
    ) -> None:
        self._policy = policy
        self._rng = rng or random.Random()
        self._move_policy = move_policy or MoveSelectionPolicy.weighted()

    def choose_move(self, snapshot: GameSnapshot) -> str:
        move, _ = self.choose_move_with_prediction(snapshot)
        return move

    def choose_move_with_prediction(
        self,
        snapshot: GameSnapshot,
    ) -> tuple[str, PolicyValueOutput]:
        prediction = self._policy.evaluate(snapshot)
        legal_moves = list(snapshot.legal_moves)

        if not legal_moves:
            raise ValueError("Cannot choose a move without any legal moves.")

        ordered_moves = [move for move in legal_moves if move in prediction.policy]
        if not ordered_moves:
            raise ValueError("Model policy did not assign probabilities to any legal moves.")

        if self._move_policy.kind == "greedy":
            if self._move_policy.epsilon > 0.0 and self._rng.random() < self._move_policy.epsilon:
                chosen_move = self._rng.choice(ordered_moves)
            else:
                chosen_move = max(ordered_moves, key=lambda move: prediction.policy[move])
        elif self._move_policy.kind == "weighted":
            weights = [prediction.policy[move] for move in ordered_moves]
            chosen_move = self._rng.choices(ordered_moves, weights=weights, k=1)[0]
        else:
            raise ValueError(f"Unknown move selection policy: {self._move_policy.kind}")

        return chosen_move, prediction
