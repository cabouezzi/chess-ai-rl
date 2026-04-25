from __future__ import annotations

from chess_engine_evaluator.game.game_snapshot import GameSnapshot
from chess_engine_evaluator.policy.policy_value_output import PolicyValueOutput


class RandomPolicyValueModel:
    def evaluate(self, snapshot: GameSnapshot) -> PolicyValueOutput:
        legal_moves = list(snapshot.legal_moves)
        if not legal_moves:
            return PolicyValueOutput(policy={}, value=0.0)

        probability = 1.0 / len(legal_moves)
        policy = {move: probability for move in legal_moves}
        return PolicyValueOutput(policy=policy, value=0.0)
