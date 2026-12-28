# SPDX-License-Identifier: Apache-2.0
"""Dense soft gating over grouped linear experts."""

import torch
from torch import nn
from torch.nn import functional as F


class L2Norm(nn.Module):
    def forward(self, x):
        return F.normalize(x, dim=-1)


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dims, *, activate_last=False):
        super().__init__()
        layers = []
        for width in hidden_dims:
            layers.extend([nn.Linear(input_dim, width), nn.ELU()])
            input_dim = width
        layers.append(nn.Linear(input_dim, output_dim))
        if activate_last:
            layers.append(nn.ELU())
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class Experts(nn.Module):
    def __init__(self, expert_num, input_dim, hidden_dims, output_dim):
        super().__init__()
        self.expert_num = expert_num
        self.output_dim = output_dim
        channels = expert_num * hidden_dims[-1]
        self.backbone = MLP(input_dim, channels, hidden_dims[:-1], activate_last=True)
        # Each expert receives a separate slice of the shared features.
        self.experts = nn.Conv1d(channels, expert_num * output_dim, kernel_size=1, groups=expert_num)

    def forward(self, x):
        features = self.backbone(x).unsqueeze(-1)
        return self.experts(features).reshape(-1, self.expert_num, self.output_dim)


class MoE(nn.Module):
    def __init__(self, expert_num, input_dim, hidden_dims, output_dim):
        super().__init__()
        self.experts = Experts(expert_num, input_dim, hidden_dims, output_dim)
        self.gating_network = nn.Sequential(MLP(input_dim, expert_num, hidden_dims), nn.Softmax(dim=-1))

    def forward(self, x):
        weights = self.gating_network(x)
        return (weights.unsqueeze(-1) * self.experts(x)).sum(dim=1), weights
