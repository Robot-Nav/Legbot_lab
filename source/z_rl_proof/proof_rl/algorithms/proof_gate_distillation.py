"""Distill a PROOF depth student with a variance net and a mask gate."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from .vanilla_student_distillation import VanillaStudentDistillation


class ProofGateDistillation(VanillaStudentDistillation):
    """Add masked terrain targets, Gaussian NLL variance supervision, and gate BCE."""

    def __init__(
        self,
        *args,
        behavior_loss_coef: float = 1.0,
        nll_loss_coef: float = 1.0,
        gate_loss_coef: float = 1.0,
        latent_warmup_iterations: int = 0,
        teacher_mask_obs_group: str = "depth_corrupt",
        **kwargs,
    ) -> None:
        super().__init__(
            *args,
            behaviour_loss_coef=behavior_loss_coef,
            warmup_iters=latent_warmup_iterations,
            **kwargs,
        )
        self.nll_loss_coef = nll_loss_coef
        self.gate_loss_coef = gate_loss_coef
        self.teacher_mask_obs_group = teacher_mask_obs_group
        self._initial_gate = None

    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.storage.step == 0:
            # Hysteresis is part of the rollout state, alongside GRU/RSSM memory.
            gate = self._raw_student.latent_adapter._gate_open
            self._initial_gate = None if gate is None else gate.clone()
        return super().act(obs)

    def _restore_student_state(self) -> None:
        super()._restore_student_state()
        if self._initial_gate is not None:
            self._raw_student.latent_adapter._gate_open = self._initial_gate.clone()

    def compute_latent_recon_loss(
        self, obs: TensorDict, student_ctx: dict[str, torch.Tensor], target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mu, log_var, raw_gate = student_ctx["mu"], student_ctx["log_var"], student_ctx["raw_gate"]
        gate_target = obs[self.teacher_mask_obs_group].reshape_as(raw_gate)

        mu_latent_loss = self.loss_fn(mu, target)
        nll_loss = (0.5 * torch.square(target - mu.detach()) * torch.exp(-log_var) + 0.5 * log_var).mean()
        # CUDA autocast disallows BCE on probabilities.
        with torch.autocast(raw_gate.device.type, enabled=False):
            gate_loss = F.binary_cross_entropy(raw_gate.float().clamp(1.0e-6, 1.0 - 1.0e-6), gate_target.float())

        total = (
            self.latent_loss_coef * mu_latent_loss
            + self.nll_loss_coef * nll_loss
            + self.gate_loss_coef * gate_loss
        )
        return total, {
            "mu_latent": mu_latent_loss,
            "nll": nll_loss,
            "gate": gate_loss,
            "teacher_mask_mean": gate_target.mean(),
            "raw_gate_mean": raw_gate.mean(),
            "log_var_mean": log_var.mean(),
        }

    def _prop_checkpoint_modules(self) -> dict[str, tuple[str, nn.Module]]:
        adapter = self._raw_student.latent_adapter
        group = self._raw_student.latent_spec.prop_obs_group
        return {
            "encoder": (f"adapter.encoders.{group}.", adapter.prop_encoder),
            "normalizer": (f"adapter.obs_normalizers.{group}.", adapter.prop_normalizer),
        }
