from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_engine_evaluator.policy.residual_block import ResidualBlock


class PolicyNetwork(nn.Module):
    stem: nn.ModuleList
    blocks: nn.ModuleList
    policy_conv: nn.Conv2d
    value_conv: nn.Conv2d
    value_fc1: nn.Linear
    value_fc2: nn.Linear

    def __init__(self, input_planes: int = 73, channels: int = 64, n_blocks: int = 4) -> None:
        super().__init__()
        self.stem = nn.ModuleList(
            [
                nn.Conv2d(in_channels=input_planes, out_channels=channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(num_features=channels),
                nn.ReLU(),
            ]
        )
        self.blocks = nn.ModuleList([ResidualBlock(channels=channels) for _ in range(n_blocks)])
        self.policy_conv = nn.Conv2d(
            in_channels=channels, out_channels=73, kernel_size=3, padding=1
        )
        self.value_conv = nn.Conv2d(in_channels=channels, out_channels=1, kernel_size=1)
        self.value_fc1 = nn.Linear(64, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for module in self.stem:
            x = module(x)

        for block in self.blocks:
            x = block(x)

        policy = self.policy_conv(x)
        policy = torch.flatten(policy, start_dim=1)

        value = self.value_conv(x)
        value = torch.flatten(value, start_dim=1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))
        return policy, value
