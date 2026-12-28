# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Teacher and student encoders with a shared Gaussian actor and value function."""

import torch
from tensordict import TensorDict
from torch import nn
from torch.distributions import Normal

from .moe import L2Norm, MLP, MoE


class StudentMoEEncoder(nn.Module):
    def __init__(self, input_dim, latent_dim, expert_num):
        super().__init__()
        self.moe = MoE(expert_num, input_dim, (512, 256, 256), latent_dim)
        self.norm_layer = L2Norm()

    def forward(self, history):
        latent, weights = self.moe(history)
        return self.norm_layer(latent), weights


class ActorCriticMoECTS(nn.Module):
    def __init__(self, obs: TensorDict, num_actions: int, latent_dim: int = 32, expert_num: int = 8):
        super().__init__()
        history_dim = obs["policy"].shape[-1]
        single_dim = obs["single_obs"].shape[-1]
        critic_dim = obs["critic"].shape[-1]

        self.teacher_encoder = nn.Sequential(MLP(critic_dim, latent_dim, (512, 256)), L2Norm())
        self.student_moe_encoder = StudentMoEEncoder(history_dim, latent_dim, expert_num)
        self.actor = MLP(latent_dim + single_dim, num_actions, (512, 256, 128))
        self.critic = MLP(latent_dim + critic_dim, 1, (512, 256, 128))
        self.std = nn.Parameter(torch.ones(num_actions))

    def forward(self, obs: TensorDict, is_teacher: bool) -> tuple[Normal, torch.Tensor]:
        if is_teacher:
            latent = self.teacher_encoder(obs["critic"])
        else:
            # Only the separate distillation step updates the student encoder.
            with torch.no_grad():
                latent, _ = self.student_moe_encoder(obs["policy"])

        mean = self.actor(torch.cat((latent, obs["single_obs"]), dim=-1))
        value = self.critic(torch.cat((latent.detach(), obs["critic"]), dim=-1))
        return Normal(mean, self.std.expand_as(mean).clamp_min(1e-6), validate_args=False), value

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        latent, _ = self.student_moe_encoder(obs["policy"])
        return self.actor(torch.cat((latent, obs["single_obs"]), dim=-1))
