"""PPO and policy distillation for quadrupeds with independently driven wheels."""

import math

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from z_rl.algorithms.variants.encoder_estimation_ppo import EncoderEstimationPPO
from z_rl.models.construction import build_model, init_cnn_weights, init_head_weights
from z_rl.storage import RolloutStorage
from z_rl.utils import resolve_class, resolve_obs_groups, resolve_target_obs_term_selector

from ..modules.rssm_memory import DeterministicRSSMMemory
from .proof_gate_distillation import ProofGateDistillation


def action_groups(tensor):
    """Leg position offsets, then wheel velocities. Both use FR, FL, RR, RL order."""
    return tensor.split((12, 4), dim=-1)


def group_entropy(std):
    """Sum independent Gaussian entropies within each actuator group."""
    legs, wheels = action_groups(std.float().log() + 0.5 * math.log(2.0 * math.pi * math.e))
    return legs.sum(-1).mean(), wheels.sum(-1).mean()


def paired_leg_loss(mean, heightmap, command):
    """Encourage left/right coordination on straight paths with symmetric terrain."""
    # The xy grid stores all 18 longitudinal samples before moving to the next row.
    scan = heightmap.reshape(-1, 9, 18)
    contrast = (scan[:, :4] - scan[:, 5:].flip(1)).abs().mean(dim=(1, 2))
    weight = torch.exp(-contrast / 0.1 - (command[:, 1] / 0.2).square() - (command[:, 2] / 0.5).square())

    # Go2W mirrors hip abduction only. Hip commands have half the position scale.
    # Wheels remain unconstrained so the controller can steer.
    legs, _ = action_groups(mean)
    right, left = legs.float().reshape(-1, 2, 2, 3).unbind(dim=2)
    hip = 0.5 * (right[..., 0] + left[..., 0])
    distance = hip.square() + (right[..., 1:] - left[..., 1:]).square().sum(-1)
    penalty = distance / (torch.sqrt(1.0 + distance) + 1.0)
    return (weight * penalty.mean(dim=1)).mean()


def privileged_term(model, name, group="priv"):
    """Resolve a training target by name, independent of privileged observation order."""
    return resolve_target_obs_term_selector(group, [name], model.obs_group_time_slice_map, model.obs_format)


class FrameworkCheckpoint:
    """Check the architecture before loading any network or optimizer state."""

    framework = "Proof-WF"

    def save(self):
        state = super().save()
        state["proof_framework"] = self.framework
        return state

    def load(self, loaded_dict, load_cfg, strict):
        # Original single-head Go2W checkpoints predate the architecture tag.
        source = loaded_dict.get("proof_framework", "Proof-WF")
        if source != self.framework:
            raise ValueError(f"Cannot load a {source} checkpoint into {self.framework}.")
        return super().load(loaded_dict, load_cfg, strict)


class WheeledPPO(FrameworkCheckpoint, EncoderEstimationPPO):
    """Supervise the first seven proprioceptive features with base velocity and wheel loads."""

    def __init__(self, *args, support_loss_coef, wheel_entropy_scale, paired_leg_loss_coef, **kwargs):
        super().__init__(*args, **kwargs)
        actor = self._raw_actor
        self.support_selector = privileged_term(actor, "wheel_support", self.target_obs_group_name)
        self.command_selector = privileged_term(actor, "velocity_commands", self.target_obs_group_name)
        if self.target_obs_selector.dim != 3 or self.support_selector.dim != 4:
            raise ValueError("Expected three velocity components and four wheel loads.")
        prop = actor.latent_adapter.group_latent_slices["prop"]
        if prop.start != 0 or prop.stop < 7:
            raise ValueError("Velocity and wheel loads must fit in the leading proprioceptive features.")
        self.support_loss_coef = support_loss_coef
        self.paired_leg_loss_coef = paired_leg_loss_coef
        self.wheel_entropy_scale = wheel_entropy_scale

    def compute_loss(self, minibatch):
        original_size = minibatch.observations.batch_size[0]
        losses, metrics = super().compute_loss(minibatch)
        # The upstream PPO step has already augmented observations and run the actor.
        obs = minibatch.observations
        priv = obs[self.target_obs_group_name]
        prediction = self.actor_forward_context["latent"][..., 3:7]
        losses["support_loss"] = F.mse_loss(prediction, self.support_selector.select(priv))
        losses["paired_leg_loss"] = paired_leg_loss(
            self.actor.distribution.mean, obs["heightmap"], self.command_selector.select(priv)
        )
        std = self.actor.distribution.std[:original_size]
        leg_entropy, wheel_entropy = group_entropy(std)
        losses["entropy"] = -(leg_entropy + self.wheel_entropy_scale * wheel_entropy)
        leg_std, wheel_std = action_groups(std.detach())
        metrics.update(leg_std=leg_std.mean(), wheel_std=wheel_std.mean())
        return losses, metrics


class HostObservationStorage(RolloutStorage):
    """Store observations in host memory while keeping actions and targets on the learner."""

    def __init__(self, num_envs, steps, obs, num_actions, device):
        # Avoid allocating a second copy of the image history on the accelerator.
        super().__init__("distillation", num_envs, steps, obs.empty(), [num_actions], device)
        pin = torch.device(device).type == "cuda"
        self.observations = TensorDict(
            {k: torch.empty(steps, *v.shape, dtype=v.dtype, device="cpu", pin_memory=pin) for k, v in obs.items()},
            batch_size=[steps, num_envs],
        )

    def generator(self):
        for batch in super().generator():
            # The checkpointed CNN transfers image chunks as it consumes them.
            obs = batch.observations
            batch.observations = TensorDict(
                {k: v if k == "depth_image" else v.to(self.device, non_blocking=True) for k, v in obs.items()},
                batch_size=obs.batch_size,
            )
            yield batch


class WheeledDistillation(FrameworkCheckpoint, ProofGateDistillation):
    """Give both actuator groups equal weight regardless of the number of joints."""

    @property
    def student_memory(self):
        return "RSSM" if isinstance(self._raw_student.latent_adapter.rnn, DeterministicRSSMMemory) else "GRU"

    def save(self):
        state = super().save()
        state["student_memory"] = self.student_memory
        return state

    def load(self, loaded_dict, load_cfg, strict):
        # Teachers initialize either student. Only student resumes require matching memory.
        if "student_state_dict" in loaded_dict and (load_cfg is None or load_cfg.get("student")):
            memory = loaded_dict.get("student_memory")
            if memory is not None and memory != self.student_memory:
                raise ValueError(f"Cannot resume {self.student_memory} training from {memory} student weights.")
        return super().load(loaded_dict, load_cfg, strict)

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        if not cfg["algorithm"].get("offload_observations", False):
            return ProofGateDistillation.construct_algorithm(obs, env, cfg, device)

        alg_class, options = resolve_class(cfg["algorithm"])
        options.pop("offload_observations")
        if options.get("symmetry_cfg") is not None:
            raise ValueError("Distillation does not support symmetry extensions.")
        groups = resolve_obs_groups(obs, cfg["obs_groups"], ["student", "teacher"])
        cfg["obs_groups"] = groups
        student = build_model(cfg["student"], obs, groups, "student", env.num_actions, env, device)
        teacher = build_model(cfg["teacher"], obs, groups, "teacher", env.num_actions, env, device)
        for role, model in (("student", student), ("teacher", teacher)):
            init_head_weights(model, cfg[role], role.title())
            init_cnn_weights(model, cfg[role], role.title())
        storage = HostObservationStorage(env.num_envs, cfg["num_steps_per_env"], obs, env.num_actions, device)
        alg = alg_class(student, teacher, storage, device=device, **options, multi_gpu_cfg=cfg["multi_gpu"])
        alg.compile(cfg.get("torch_compile_mode"))
        return alg

    def compute_behavior_loss(self, actions, teacher_actions):
        legs, wheels = action_groups((actions - teacher_actions).float().square())
        return 0.5 * (legs.mean() + wheels.mean())
