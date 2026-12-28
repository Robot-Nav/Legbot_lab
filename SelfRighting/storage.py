# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Time-major rollout buffer with separate teacher and student sampling."""

import torch
from tensordict import TensorDict


class RolloutStorageCTS:
    def __init__(self, obs: TensorDict, num_actions: int, horizon: int, teacher_count: int):
        self.num_envs = obs.batch_size[0]
        self.device = obs["policy"].device
        self.horizon = horizon
        self.teacher_count = teacher_count
        shape = (horizon, self.num_envs)
        self.data = TensorDict(
            {
                "obs": TensorDict(
                    {key: value.new_empty((horizon, *value.shape)) for key, value in obs.items()},
                    batch_size=shape,
                ),
                "actions": torch.empty(*shape, num_actions, device=self.device),
                "mu": torch.empty(*shape, num_actions, device=self.device),
                "sigma": torch.empty(*shape, num_actions, device=self.device),
                "log_prob": torch.empty(shape, device=self.device),
                "values": torch.empty(shape, device=self.device),
                "returns": torch.empty(shape, device=self.device),
                "advantages": torch.empty(shape, device=self.device),
                "rewards": torch.empty(shape, device=self.device),
                "dones": torch.empty(shape, dtype=torch.bool, device=self.device),
            },
            batch_size=shape,
            device=self.device,
        )

    def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float):
        data = self.data
        values = data["values"]
        advantage = torch.zeros_like(last_values)
        for step in reversed(range(self.horizon)):
            discount = gamma * (~data["dones"][step]).float()
            delta = data["rewards"][step] + discount * last_values - values[step]
            advantage = delta + discount * lam * advantage
            data["returns"][step] = advantage + values[step]
            last_values = values[step]

        advantages = data["returns"] - values
        data["advantages"].copy_((advantages - advantages.mean()) / (advantages.std() + 1e-8))

    def mini_batches(self, batches: int, epochs: int, *, student_only: bool = False):
        # Shuffle each group independently. Environment-major indices keep
        # student samples out of the teacher portion of each batch.
        n_teacher = self.teacher_count * self.horizon
        n_student = (self.num_envs - self.teacher_count) * self.horizon
        if n_teacher % batches or n_student % batches:
            raise ValueError("Both groups must divide evenly into mini-batches.")
        teachers = torch.randperm(n_teacher, device=self.device).view(batches, -1)
        students = torch.randperm(n_student, device=self.device).view(batches, -1) + n_teacher
        indices = students if student_only else torch.cat((teachers, students), dim=1)
        steps = indices.remainder(self.horizon)
        envs = indices.div(self.horizon, rounding_mode="floor")
        data = self.data["obs"] if student_only else self.data
        for _ in range(epochs):
            for batch in range(batches):
                yield data[steps[batch], envs[batch]]
