from __future__ import annotations

import torch

from chess_engine_evaluator.game.game_snapshot import GameSnapshot
from chess_engine_evaluator.policy.fixed_action_space import FixedActionSpace
from chess_engine_evaluator.policy.policy_decoder import PolicyDecoder
from chess_engine_evaluator.policy.policy_network import PolicyNetwork
from chess_engine_evaluator.policy.policy_value_output import PolicyValueOutput
from chess_engine_evaluator.policy.position_encoder import PositionEncoder


class ChessRLPolicy:
    encoder: PositionEncoder
    network: PolicyNetwork
    decoder: PolicyDecoder

    def __init__(
        self,
        action_space: FixedActionSpace | None = None,
        channels: int = 64,
        n_blocks: int = 4,
        encoder: PositionEncoder | None = None,
        network: PolicyNetwork | None = None,
        decoder: PolicyDecoder | None = None,
    ) -> None:
        self.encoder = encoder or PositionEncoder()
        self.network = network or PolicyNetwork(input_planes=73, channels=channels, n_blocks=n_blocks)
        self.decoder = decoder or PolicyDecoder(action_space=action_space)

    def evaluate(self, snapshot: GameSnapshot) -> PolicyValueOutput:
        self.network.eval()
        input_tensor = self.encoder.encode(snapshot).unsqueeze(0)
        with torch.no_grad():
            policy_logits, value = self.network(input_tensor)
        return self.decoder.decode_legal_policy(
            policy_logits.squeeze(0),
            snapshot.legal_moves,
            value.squeeze(0),
        )

    def forward(self, batch_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.network(batch_tensor)

    def train(self) -> None:
        self.network.train()

    def eval(self) -> None:
        self.network.eval()

    def parameters(self):
        return self.network.parameters()
