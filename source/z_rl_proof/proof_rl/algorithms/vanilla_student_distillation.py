"""Distillation that seeds the student head and prop encoder from the teacher."""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from z_rl.algorithms.distillation import Distillation
from z_rl.utils.checkpoint import module_state_dict_from_checkpoint


class VanillaStudentDistillation(Distillation):
    """Fit the teacher's heightmap latent and add action MSE after warmup."""

    def __init__(
        self,
        *args,
        behaviour_loss_coef: float = 1.0,
        latent_loss_coef: float = 1.0,
        frozen_prop_encoder: bool = False,
        warmup_iters: int = 0,
        initialize_student_from_teacher: bool = True,
        teacher_exterio_obs_group: str = "heightmap",
        use_muon: bool = True,
        muon_adamw_weight_decay: float = 0.01,
        **kwargs,
    ) -> None:
        if warmup_iters < 0:
            raise ValueError(f"`warmup_iters` must be >= 0, got {warmup_iters}.")
        kwargs["loss_type"] = "mse"
        kwargs["student_stochastic_output"] = False
        # Build the optimizer while every parameter is still trainable so warmup can toggle requires_grad.
        super().__init__(*args, use_muon=use_muon, muon_adamw_weight_decay=muon_adamw_weight_decay, **kwargs)

        self.behaviour_loss_coef = behaviour_loss_coef
        self.latent_loss_coef = latent_loss_coef
        self.frozen_prop_encoder = bool(frozen_prop_encoder)
        self.warmup_iters = int(warmup_iters)
        self.initialize_student_from_teacher = bool(initialize_student_from_teacher)

        self._teacher_exterio_slice = self._raw_teacher.latent_adapter.group_latent_slices[
            teacher_exterio_obs_group
        ]
        self._student_exterio_slice = self._raw_student.latent_adapter.group_latent_slices[
            self._raw_student.latent_spec.image_obs_group
        ]

        if self.frozen_prop_encoder:
            _, prop_encoder = self._prop_checkpoint_modules()["encoder"]
            prop_encoder.requires_grad_(False)
            print(f"[{type(self).__name__}] prop encoder stays fixed.")

        if self.warmup_iters > 0:
            self._set_trainable(False)
            print(
                f"[{type(self).__name__}] warmup for {self.warmup_iters} iterations keeps prop encoder and head fixed."
            )

    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.num_updates < self.warmup_iters:
            self.student.get_latent(obs)
            student_actions = None
        else:
            student_actions = self.student(obs, stochastic_output=False)
        return self.record_transition(obs, student_actions)

    def record_transition(self, obs: TensorDict, student_actions: torch.Tensor | None) -> torch.Tensor:
        with torch.no_grad():
            teacher_actions, teacher_ctx = self.teacher.forward_with_context(obs)
            target = teacher_ctx["latent"][..., self._teacher_exterio_slice]

        actions = teacher_actions if student_actions is None else student_actions.to(dtype=teacher_actions.dtype)
        self.transition.actions = actions.detach()
        self.transition.teacher_actions = teacher_actions.detach()
        self.transition.teacher_latent_target = target.detach()
        self.transition.observations = obs
        return actions

    def _restore_student_state(self) -> None:
        self.student.reset(hidden_state=self.last_hidden_states[0])
        self.student.detach_hidden_state()

    def update(self) -> dict[str, float]:
        """Run distillation on the collected rollout."""
        warmup = self.num_updates < self.warmup_iters
        if self.num_updates == self.warmup_iters and self.warmup_iters > 0:
            self._set_trainable(True)

        self.num_updates += 1
        metric_sums: dict[str, torch.Tensor] = {}
        loss = 0
        cnt = 0

        for _ in range(self.num_learning_epochs):
            self._restore_student_state()
            for step, batch in enumerate(self.storage.generator(), start=1):
                obs = batch.observations
                with torch.amp.autocast(
                    device_type=torch.device(self.device).type,
                    enabled=self.use_mixed_precision,
                    dtype=torch.bfloat16,
                ):
                    actions, student_ctx = self.student.forward_with_context(obs, stochastic_output=False)
                    _loss, metrics = self.compute_latent_recon_loss(obs, student_ctx, batch.teacher_latent_target)
                    if not warmup:
                        behavior_loss = self.compute_behavior_loss(actions, batch.teacher_actions)
                        metrics["behavior"] = behavior_loss
                        _loss = _loss + self.behaviour_loss_coef * behavior_loss

                loss = loss + _loss
                for key, value in metrics.items():
                    metric_sums[key] = metric_sums.get(key, 0) + value.detach().float()

                cnt += 1

                # Finish a short final sequence before rewinding the recurrent state.
                if step % self.gradient_length == 0 or step == self.storage.num_transitions_per_env:
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self.student.detach_hidden_state()
                    loss = 0

                # Reset dones
                dones = batch.dones.view(-1)
                self.student.reset(dones)
                self.student.detach_hidden_state(dones)

        # Store the last hidden states for next update
        self.last_hidden_states = (self.student.get_hidden_state(), self.teacher.get_hidden_state())
        self.student.detach_hidden_state()

        # Update the normalizer from the collected rollout after optimization
        self.student.update_normalization(self.storage.observations.flatten(0, 1))

        # Clear the storage
        self.storage.clear()

        # Return the average metrics over all batches
        return_metrics = {key: (value / cnt).item() for key, value in metric_sums.items()}
        return_metrics["warmup"] = float(warmup)
        return return_metrics

    def compute_behavior_loss(self, actions: torch.Tensor, teacher_actions: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(actions, teacher_actions)

    def compute_latent_recon_loss(
        self, obs: TensorDict, student_ctx: dict[str, torch.Tensor], target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        latent_loss = self.loss_fn(student_ctx["latent"][..., self._student_exterio_slice], target)
        return self.latent_loss_coef * latent_loss, {"latent": latent_loss}

    def save(self) -> dict:
        saved_dict = super().save()
        saved_dict["num_updates"] = self.num_updates
        return saved_dict

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        from_teacher = self.initialize_student_from_teacher and (
            load_cfg is None
            and "student_state_dict" not in loaded_dict
            and ("actor_state_dict" in loaded_dict or "teacher_state_dict" in loaded_dict)
        )
        if from_teacher:
            load_cfg = {"teacher": True, "iteration": False, "student_modules": {"head": "teacher"}}

        loaded_iteration = super().load(loaded_dict, load_cfg, strict)

        if from_teacher:
            state = module_state_dict_from_checkpoint(loaded_dict, "latent_adapter", role="teacher")
            for prefix, module in self._prop_checkpoint_modules().values():
                prop_state = {
                    key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)
                }
                module.load_state_dict(prop_state, strict=True)
            print(f"[{type(self).__name__}] initialized head and prop encoder from teacher.")
        elif loaded_iteration:
            self.num_updates = int(
                loaded_dict["num_updates"] if "num_updates" in loaded_dict else loaded_dict["iter"] + 1
            )

        if self.warmup_iters > 0:
            self._set_trainable(self.num_updates >= self.warmup_iters)

        return loaded_iteration

    def _prop_checkpoint_modules(self) -> dict[str, tuple[str, nn.Module]]:
        adapter = self._raw_student.latent_adapter
        group = self._raw_student.latent_spec.prop_obs_group
        return {
            "encoder": (f"encoders.{group}.", adapter.prop_encoder),
            "normalizer": (f"obs_normalizers.{group}.", adapter.prop_normalizer),
        }

    def _set_trainable(self, trainable: bool) -> None:
        self._raw_student.head.requires_grad_(trainable)
        if not self.frozen_prop_encoder:
            _, prop_encoder = self._prop_checkpoint_modules()["encoder"]
            prop_encoder.requires_grad_(trainable)
