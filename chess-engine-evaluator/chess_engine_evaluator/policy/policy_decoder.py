from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from chess_engine_evaluator.policy.fixed_action_space import FixedActionSpace, build_fixed_chess_action_space
from chess_engine_evaluator.policy.policy_value_output import PolicyValueOutput


class PolicyDecoder:
    action_space: FixedActionSpace

    def __init__(self, action_space: FixedActionSpace | None = None) -> None:
        self.action_space = action_space or build_fixed_chess_action_space()

    def decode_legal_policy(
        self,
        policy_logits: torch.Tensor,
        legal_moves: Sequence[str],
        value: torch.Tensor | float,
    ) -> PolicyValueOutput:
        legal_move_indices = torch.tensor(
            [self.action_space.move_to_index[move] for move in legal_moves],
            dtype=torch.long,
        )
        move_distribution = policy_logits[legal_move_indices]
        move_distribution = torch.softmax(move_distribution, dim=0)
        policy = dict(zip(legal_moves, move_distribution.detach().tolist()))

        if isinstance(value, torch.Tensor):
            scalar_value = float(value.squeeze().detach().item())
        else:
            scalar_value = float(value)

        return PolicyValueOutput(policy=policy, value=scalar_value)

    def dense_policy_target(self, policy: Mapping[str, float]) -> list[float]:
        target_policy = [0.0] * len(self.action_space.index_to_move)
        for move, probability in policy.items():
            action_index = self.action_space.move_to_index[move]
            target_policy[action_index] = float(probability)
        return target_policy
