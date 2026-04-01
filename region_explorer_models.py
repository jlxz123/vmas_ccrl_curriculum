from __future__ import annotations

"""Shared 32x32 control model for autonomous exploration and intent finetuning."""

import torch
import torch.nn as nn

from discrete_action_space import NUM_DISCRETE_ACTIONS


def _group_count(num_channels: int) -> int:
    for group_count in (8, 4, 2):
        if num_channels % group_count == 0:
            return group_count
    return 1


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.norm1 = nn.GroupNorm(_group_count(channels), channels)
        self.act1 = nn.SiLU()
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.norm2 = nn.GroupNorm(_group_count(channels), channels)
        self.out_act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = x + residual
        return self.out_act(x)


class RegionExplorerModel(nn.Module):
    """Single 32x32 actor-critic backbone used across the project."""

    map_observation_size = 32

    def __init__(self):
        super().__init__()
        self.map_encoder = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_group_count(32), 32),
            nn.SiLU(),
            ResidualConvBlock(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_group_count(64), 64),
            nn.SiLU(),
            ResidualConvBlock(64),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_group_count(96), 96),
            nn.SiLU(),
            ResidualConvBlock(96),
            nn.Flatten(),
            nn.Linear(96 * 4 * 4, 256),
            nn.SiLU(),
        )
        self.sensor_encoder = nn.Sequential(
            nn.Linear(7, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 64, 256),
            nn.SiLU(),
            nn.Linear(256, 192),
            nn.SiLU(),
        )
        self.actor_head = nn.Sequential(
            nn.Linear(192, 96),
            nn.SiLU(),
            nn.Linear(96, NUM_DISCRETE_ACTIONS),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(192, 96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )

        final_actor_linear = self.actor_head[-1]
        if isinstance(final_actor_linear, nn.Linear):
            nn.init.orthogonal_(final_actor_linear.weight, gain=0.01)
            nn.init.zeros_(final_actor_linear.bias)

        final_critic_linear = self.critic_head[-1]
        if isinstance(final_critic_linear, nn.Linear):
            nn.init.orthogonal_(final_critic_linear.weight, gain=1.0)
            nn.init.zeros_(final_critic_linear.bias)

    def encode(self, s_map: torch.Tensor, s_sensor: torch.Tensor) -> torch.Tensor:
        leading_shape = s_map.shape[:-3]
        flat_s_map = s_map.reshape(-1, *s_map.shape[-3:])
        flat_s_sensor = s_sensor.reshape(-1, s_sensor.shape[-1])

        map_features = self.map_encoder(flat_s_map)
        sensor_features = self.sensor_encoder(flat_s_sensor)
        fused = self.fusion(torch.cat([map_features, sensor_features], dim=-1))
        return fused.reshape(*leading_shape, fused.shape[-1])

    def actor_params(self, s_map: torch.Tensor, s_sensor: torch.Tensor) -> torch.Tensor:
        return self.actor_head(self.encode(s_map, s_sensor))

    def value(self, s_map: torch.Tensor, s_sensor: torch.Tensor) -> torch.Tensor:
        return self.critic_head(self.encode(s_map, s_sensor))
def build_region_explorer_model() -> nn.Module:
    return RegionExplorerModel()
