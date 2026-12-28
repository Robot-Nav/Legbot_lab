# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Concurrent teacher-student PPO with a separate MoE distillation update."""

from itertools import chain

import torch
from tensordict import TensorDict
from torch import nn

from . import ROLLOUT_STEPS
from .model import ActorCriticMoECTS
from .storage import RolloutStorageCTS


class MoECTS:
    horizon = ROLLOUT_STEPS
    epochs = 5
    batches = 4
    teacher_ratio = 0.75
    gamma = 0.99
    lam = 0.95
    clip = 0.2
    entropy_coef = 0.01
    load_balance_coef = 0.01
    desired_kl = 0.01
    max_grad_norm = 1.0

    def __init__(self, obs: TensorDict, num_actions: int):
        num_envs = obs.batch_size[0]
        if num_envs < 4:
            raise ValueError("Use at least four parallel environments.")
        device = obs["policy"].device
        self.policy = ActorCriticMoECTS(obs, num_actions).to(device)
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.policy.teacher_encoder.parameters()},
                {"params": self.policy.critic.parameters()},
                {"params": self.policy.actor.parameters()},
                {"params": [self.policy.std]},
            ],
            lr=1e-3,
        )
        self.optimizer_stu_enc = torch.optim.Adam(self.policy.student_moe_encoder.parameters(), lr=1e-3)

        # Spread student environments across the scene. Store teachers first.
        self.teacher_count = int(num_envs * self.teacher_ratio)
        n_student = num_envs - self.teacher_count
        students = torch.arange(n_student, device=device) * num_envs // n_student
        teacher_mask = torch.ones(num_envs, dtype=torch.bool, device=device)
        teacher_mask[students] = False
        teachers = teacher_mask.nonzero(as_tuple=True)[0]
        self.order = torch.cat((teachers, students))
        self.env_order = self.order.argsort()
        self.storage = RolloutStorageCTS(obs, num_actions, self.horizon, self.teacher_count)

    def _evaluate(self, obs: TensorDict, split: int, actions: torch.Tensor | None = None):
        """Sample a rollout action or score a stored action for each group."""
        def evaluate_group(group, teacher):
            dist, value = self.policy(obs[group], teacher)
            action = dist.sample() if actions is None else actions[group]
            return (
                action,
                value.squeeze(-1),
                dist.log_prob(action).sum(-1),
                dist.mean,
                dist.stddev,
                dist.entropy().sum(-1),
            )

        teacher = evaluate_group(slice(None, split), True)
        student = evaluate_group(slice(split, None), False)
        return tuple(torch.cat(pair) for pair in zip(teacher, student))

    @torch.inference_mode()
    def rollout(self, env, obs: TensorDict) -> TensorDict:
        for step in range(self.horizon):
            transition = self.storage.data[step]
            # Copy before stepping because the simulator reuses observation buffers.
            transition["obs"].copy_(obs[self.order])
            action, value, log_prob, mu, sigma, _ = self._evaluate(transition["obs"], self.teacher_count)
            transition["actions"].copy_(action)
            transition["values"].copy_(value)
            transition["log_prob"].copy_(log_prob)
            transition["mu"].copy_(mu)
            transition["sigma"].copy_(sigma)

            obs, rewards, dones, extras = env.step(action[self.env_order])
            rewards = rewards[self.order]
            if "time_outs" in extras:
                rewards += self.gamma * value * extras["time_outs"][self.order]
            transition["rewards"].copy_(rewards)
            transition["dones"].copy_(dones[self.order])

        teacher, student = self.order.split([self.teacher_count, self.order.numel() - self.teacher_count])
        _, v_teacher = self.policy(obs[teacher], True)
        _, v_student = self.policy(obs[student], False)
        last_values = torch.cat((v_teacher, v_student)).squeeze(-1)
        self.storage.compute_returns(last_values, self.gamma, self.lam)
        return obs

    @torch.no_grad()
    def _adapt_learning_rate(self, batch, mu, sigma):
        kl = (
            torch.log(sigma / batch["sigma"] + 1e-5)
            + (batch["sigma"].square() + (batch["mu"] - mu).square()) / (2 * sigma.square())
            - 0.5
        ).sum(-1).mean().item()
        rate = self.optimizer.param_groups[0]["lr"]
        if kl > 2 * self.desired_kl:
            rate = max(1e-5, rate / 1.5)
        elif 0 < kl < self.desired_kl / 2:
            rate = min(1e-2, rate * 1.5)
        for group in self.optimizer.param_groups:
            group["lr"] = rate

    def _ppo_step(self, batch: TensorDict):
        split = self.teacher_count * self.horizon // self.batches
        _, value, log_prob, mu, sigma, entropy = self._evaluate(batch["obs"], split, batch["actions"])
        self._adapt_learning_rate(batch, mu, sigma)

        ratio = (log_prob - batch["log_prob"]).exp()
        neg_adv = -batch["advantages"]
        surrogate = torch.maximum(neg_adv * ratio, neg_adv * ratio.clamp(1 - self.clip, 1 + self.clip))
        # Both populations contribute equally despite their different sizes.
        policy_loss = surrogate[:split].mean() + surrogate[split:].mean()

        old_value = batch["values"]
        clipped = old_value + (value - old_value).clamp(-self.clip, self.clip)
        target = batch["returns"]
        value_loss = torch.maximum((value - target).square(), (clipped - target).square()).mean()
        loss = policy_loss + value_loss - self.entropy_coef * entropy.mean()

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        params = chain.from_iterable(group["params"] for group in self.optimizer.param_groups)
        nn.utils.clip_grad_norm_(params, self.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        return policy_loss.detach(), value_loss.detach()

    def _student_step(self, obs: TensorDict):
        student, weights = self.policy.student_moe_encoder(obs["policy"])
        with torch.no_grad():
            teacher = self.policy.teacher_encoder(obs["critic"])
        latent_loss = (student - teacher).square().mean()
        imbalance = (weights.mean(0) - 1 / weights.shape[-1]).square().mean()
        loss = latent_loss + self.load_balance_coef * imbalance

        self.optimizer_stu_enc.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.policy.student_moe_encoder.parameters(), self.max_grad_norm, error_if_nonfinite=True
        )
        self.optimizer_stu_enc.step()
        return latent_loss.detach()

    def update(self) -> tuple[float, float, float]:
        policy = value = latent = 0.0
        for batch in self.storage.mini_batches(self.batches, self.epochs):
            policy_loss, value_loss = self._ppo_step(batch)
            policy = policy + policy_loss
            value = value + value_loss
        for obs in self.storage.mini_batches(self.batches, self.epochs, student_only=True):
            latent = latent + self._student_step(obs)
        n = self.epochs * self.batches
        return (policy / n).item(), (value / n).item(), (latent / n).item()
