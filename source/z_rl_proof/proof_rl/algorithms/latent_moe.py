"""Proof-MoE losses for heightmap PPO, depth distillation and recurrent PPO."""

from copy import deepcopy

import torch

from .vision_ppo import VisionPPO
from .wheeled import WheeledDistillation, WheeledPPO, action_groups


def router_balance(head, latent):
    """Balance average expert use over open gates. A fully blind batch contributes zero."""
    weights = head.routing_weights(latent)
    active = latent[..., -1:].detach().float()
    count = active.sum()
    usage = (weights * active).sum(dim=0) / count.clamp_min(1)
    experts = weights.shape[-1]
    balance = experts * (usage - 1.0 / experts).square().sum() * (count > 0)
    return balance, usage.detach()


def retention_error(mean, reference, terrain_group):
    """Equal weight for legs and wheels, restricted to slopes, ordinary stairs and discrete obstacles."""
    legs, wheels = action_groups((mean.float() - reference.float()).square())
    error = 0.5 * (legs.mean(dim=-1) + wheels.mean(dim=-1))
    familiar = (terrain_group.squeeze(-1) < 2).float()
    return (error * familiar).sum() / familiar.sum().clamp_min(1)


class MoEPPO(WheeledPPO):
    """Keep a fixed copy of the warm-up policy through subsequent parkour resumes."""

    framework = "Proof-MoE"

    def __init__(self, *args, balance_loss_coef, retention_loss_coef, pretrain_terrain, **kwargs):
        super().__init__(*args, **kwargs)
        self.balance_loss_coef = balance_loss_coef
        self.retention_loss_coef = retention_loss_coef
        self.pretrain_terrain = pretrain_terrain
        # Construct before the first rollout. A live Gaussian can cache tensors with autograd history.
        self._frozen_actor = None if pretrain_terrain else deepcopy(self._raw_actor).eval().requires_grad_(False)
        self.reference = None

    def save(self):
        state = super().save()
        state["moe_warmup"] = self.pretrain_terrain
        if self.reference is not None:
            state["moe_reference"] = self.reference.state_dict()
        return state

    def load(self, loaded_dict, load_cfg, strict):
        loaded = super().load(loaded_dict, load_cfg, strict)
        if self.pretrain_terrain or (load_cfg is not None and not load_cfg.get("actor")):
            return loaded
        # Never replace the original reference with a later, potentially degraded parkour actor.
        state = loaded_dict.get("moe_reference")
        if loaded_dict.get("moe_warmup"):
            state = loaded_dict["actor_state_dict"]
        self.reference = None
        if state is not None:
            self.reference = self._frozen_actor
            self.reference.load_state_dict(state)
        elif self.retention_loss_coef:
            print("[Proof-MoE] No warm-up policy in this checkpoint. Retention is inactive.")
        return loaded

    def compute_loss(self, minibatch):
        losses, metrics = super().compute_loss(minibatch)
        # PPO applies each <name>_coef once. The parent has already mirrored the minibatch.
        latent = self.actor_forward_context["latent"]
        losses["balance_loss"], usage = router_balance(self._raw_actor.head, latent)
        metrics.update({f"expert_{idx}_usage": weight for idx, weight in enumerate(usage)})
        metrics["route_active"] = latent[:, -1].detach().float().mean()
        if self.reference is not None and self.retention_loss_coef:
            obs = minibatch.observations
            with torch.no_grad():
                target = self.reference(obs)
            losses["retention_loss"] = retention_error(self.actor.distribution.mean, target, obs["terrain_group"])
        return losses, metrics


class MoEDistillation(WheeledDistillation):
    """After latent warm-up, train the student's router and experts with the action decoder."""

    framework = "Proof-MoE"

    def __init__(self, *args, balance_loss_coef, **kwargs):
        super().__init__(*args, **kwargs)
        self.balance_loss_coef = balance_loss_coef

    def compute_latent_recon_loss(self, obs, student_ctx, target):
        total, metrics = super().compute_latent_recon_loss(obs, student_ctx, target)
        # The base update increments num_updates before replaying the first step.
        if self.num_updates > self.warmup_iters:
            balance, usage = router_balance(self._raw_student.head, student_ctx["latent"])
            metrics["balance_loss"] = balance
            metrics.update({f"expert_{idx}_usage": weight for idx, weight in enumerate(usage)})
            total = total + self.balance_loss_coef * balance
        return total, metrics


class MoEVisionPPO(VisionPPO):
    """Regularize routing once per replayed sequence, outside the reconstruction loss."""

    framework = "Proof-MoE"

    def _policy_regularizer(self, latent):
        balance, _ = router_balance(self._raw_student.head, latent)
        return self.options["balance_loss_coef"] * balance
