"""Fine-tune a distilled GRU or RSSM student with PPO and a privileged heightmap critic."""

import math

import torch
from tensordict import TensorDict
from torch import nn
from z_rl.models.construction import build_model

from .wheeled import WheeledDistillation, paired_leg_loss, privileged_term


def select_memory(state, ids):
    """Select environments on axis 1 of a GRU state or both components of an RSSM state."""
    if state is None:
        return None
    if isinstance(state, tuple):
        return tuple(component[:, ids].clone() for component in state)
    return state[:, ids].clone()


def gae(rewards, values, dones, last, gamma, lam):
    """Estimate returns after the timeout bootstrap has been added to rewards."""
    advantage = torch.zeros_like(last)
    result = torch.empty_like(values)
    for t in reversed(range(len(rewards))):
        keep = (~dones[t].bool()).float()
        delta = rewards[t] + gamma * keep * last - values[t]
        advantage = delta + gamma * lam * keep * advantage
        result[t] = advantage
        last = values[t]
    normalized = (result - result.mean()) / result.std(unbiased=False).clamp_min(1e-6)
    return result + values, normalized


def policy_terms(mean, old, action, sigma, advantage, clip_param):
    """Compute the PPO surrogate and KL for Gaussians with shared fixed variance."""
    shift = (mean - old) / sigma
    kl = 0.5 * shift.square().sum(-1)
    log_ratio = (shift * ((action - old) / sigma)).sum(-1) - kl
    ratio = log_ratio.clamp(-15.0, 15.0).exp()
    clipped = ratio.clamp(1.0 - clip_param, 1.0 + clip_param)
    objective = torch.minimum(ratio * advantage, clipped * advantage)
    return -objective.mean(), kl.mean(), (ratio != clipped).float().mean()


class VisionPPO(WheeledDistillation):
    """Replay full trajectories across subsets of environments, including the student's gate state."""

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        options = cfg["algorithm"]
        if not options["offload_observations"] or cfg["multi_gpu"]:
            raise ValueError("Vision PPO uses a single learner with host rollouts.")
        if min(options["leg_std"], options["wheel_std"]) <= 0:
            raise ValueError("The action standard deviations must be positive.")
        algo = WheeledDistillation.construct_algorithm(obs, env, cfg, device)
        algo.options = options
        algo.critic_groups = tuple(cfg["obs_groups"]["critic"])
        algo.critic = build_model(options["critic_cfg"], obs, cfg["obs_groups"], "critic", 1, env, device)
        algo.critic_optimizer = torch.optim.Adam(algo.critic.parameters(), lr=options["critic_learning_rate"])
        algo.velocity = privileged_term(algo.critic, "base_lin_vel")
        algo.support = privileged_term(algo.critic, "wheel_support")
        algo.command = privileged_term(algo.critic, "velocity_commands")
        algo.means = torch.empty_like(algo.storage.actions)
        algo.values = torch.empty_like(algo.storage.rewards)
        algo.sigma = algo.means.new_tensor([options["leg_std"]] * 12 + [options["wheel_std"]] * 4)
        algo.critic_ready = False
        algo.student_ready = False
        return algo

    def load(self, loaded_dict, load_cfg, strict):
        state = loaded_dict.get("vision_ppo")
        if load_cfg is None and "student_state_dict" in loaded_dict and state is None:
            # A fresh PPO stage reuses the distilled weights, with a new Adam optimizer.
            load_cfg = {"student": True, "teacher": True, "iteration": True, "optimizer": False}
        loaded = super().load(loaded_dict, load_cfg, strict)
        if "student_state_dict" in loaded_dict and (load_cfg is None or load_cfg.get("student")):
            self.student_ready = True
        if state is not None:
            self.critic.load_state_dict(state["critic"])
            self.critic_optimizer.load_state_dict(state["optimizer"])
            self.learning_rate = self.optimizer.param_groups[0]["lr"]
            self.critic_ready = True
        elif "critic_state_dict" in loaded_dict and not self.critic_ready:
            self.critic.load_state_dict(loaded_dict["critic_state_dict"])
            self.critic_ready = True
        return loaded

    def save(self):
        result = super().save()
        result["vision_ppo"] = {
            "critic": self.critic.state_dict(),
            "optimizer": self.critic_optimizer.state_dict(),
        }
        return result

    def act(self, obs):
        if not self.student_ready or not self.critic_ready:
            raise RuntimeError("Vision PPO requires a distilled student and a heightmap PPO critic.")
        t = self.storage.step
        if t == 0:
            self.start_hidden = self.student.get_hidden_state()
            self.start_gate = self.student.latent_adapter._gate_open
        mean = self.student(obs, stochastic_output=False)
        self.means[t].copy_(mean)
        self.values[t].copy_(self.critic(obs))
        return self.record_transition(obs, mean + torch.randn_like(mean) * self.sigma)

    def process_env_step(self, obs, rewards, dones, extras):
        if "time_outs" in extras:
            timeout = extras["time_outs"].to(self.device).bool().view(-1)
            value = self.values[self.storage.step].view(-1)
            if "time_outs_obs" in extras:
                terminal = extras["time_outs_obs"].to(self.device)
                target = self.critic(terminal).view(-1)
                if target.numel() == value.numel():
                    value = target
                else:
                    value = value.clone()
                    value[timeout] = target
            rewards = rewards.view(-1) + self.options["gamma"] * value * timeout
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs):
        self.returns, self.adv = gae(
            self.storage.rewards,
            self.values,
            self.storage.dones,
            self.critic(obs),
            self.options["gamma"],
            self.options["lam"],
        )

    def _policy_regularizer(self, latent):
        """Extra actor loss over the replayed sequence, independent of reconstruction."""
        return 0.0

    def _sequence(self, ids, critic_obs):
        """Restore memory and the gate at the start of the rollout, then replay each reset."""
        st = self.storage
        self.student.reset(hidden_state=select_memory(self.start_hidden, ids))
        if self.start_gate is not None:
            self.student.latent_adapter._gate_open = self.start_gate[ids].clone()

        inputs = st.observations.select("prop", "depth_corrupt")[:, ids].to(self.device, non_blocking=True)
        means, reconstruction, latents = [], [], []
        for t in range(st.num_transitions_per_env):
            obs = TensorDict(
                {
                    "prop": inputs["prop"][t],
                    "depth_corrupt": inputs["depth_corrupt"][t],
                    "depth_image": st.observations["depth_image"][t, ids],
                },
                batch_size=[inputs.batch_size[1]],
            )
            mean, ctx = self.student.forward_with_context(obs, stochastic_output=False)
            loss, _ = self.compute_latent_recon_loss(obs, ctx, st.teacher_latent_targets[t, ids])
            means.append(mean)
            latents.append(ctx["latent"])
            reconstruction.append(loss)
            self.student.reset(st.dones[t, ids].view(-1))

        cfg = self.options
        mean = torch.stack(means)
        surrogate, kl, clip = policy_terms(
            mean,
            self.means[:, ids],
            st.actions[:, ids],
            self.sigma,
            self.adv[:, ids, 0].clone(),
            cfg["clip_param"],
        )
        imitation = self.compute_behavior_loss(mean, st.teacher_actions[:, ids])
        latent = torch.cat(latents)
        pred = latent[:, :7]
        priv = critic_obs["priv"]
        velocity = (pred[:, :3] - self.velocity.select(priv)).square().mean()
        support = (pred[:, 3:7] - self.support.select(priv)).square().mean()
        bilateral = paired_leg_loss(mean.flatten(0, 1), critic_obs["heightmap"], self.command.select(priv))
        loss = (
            surrogate
            + self.behaviour_loss_coef * imitation
            + cfg["reconstruction_coef"] * torch.stack(reconstruction).mean()
            + cfg["estimation_loss_coef"] * velocity
            + cfg["support_loss_coef"] * support
            + cfg["paired_leg_loss_coef"] * bilateral
            + self._policy_regularizer(latent)
        )
        return loss, torch.stack((surrogate, kl, clip, imitation)).detach()

    def update(self):
        st = self.storage
        # Keep the live rollout state across updates, regardless of mini-batch order.
        hidden = self.student.get_hidden_state()
        gate = self.student.latent_adapter._gate_open
        self.num_updates += 1
        batch_size = math.ceil(st.num_envs / self.options["num_mini_batches"])
        spans = [slice(s, min(s + batch_size, st.num_envs)) for s in range(0, st.num_envs, batch_size)]
        rows, losses = [], []
        target_kl = self.options["desired_kl"]
        for _ in range(self.num_learning_epochs):
            for idx in torch.randperm(len(spans), device="cpu").tolist():
                ids = spans[idx]
                inputs = st.observations.select(*self.critic_groups)[:, ids].reshape(-1).to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                loss, metrics = self._sequence(ids, inputs)
                kl = float(metrics[1])
                if not torch.isfinite(metrics).all() or not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite vision PPO loss or metric.")
                if not rows and kl > 1e-3:
                    raise RuntimeError(
                        f"Recurrent replay differs from the rollout before optimization (KL={kl:.5f})."
                    )
                rows.append(metrics)
                # Skip stale policy samples. Their returns remain useful for the critic.
                if kl < 3.0 * target_kl:
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        self.student.parameters(), self.max_grad_norm, error_if_nonfinite=True
                    )
                    self.optimizer.step()
                del loss

                target = self.returns[:, ids].reshape(-1).clone()
                self.critic_optimizer.zero_grad(set_to_none=True)
                prediction = self.critic(inputs).view(-1)
                value_loss = (prediction - target).square().mean()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm, error_if_nonfinite=True)
                self.critic_optimizer.step()
                losses.append(value_loss.detach())

        self.student.reset(hidden_state=hidden)
        self.student.latent_adapter._gate_open = gate
        metrics = dict(zip(("surrogate", "kl", "clip_fraction", "behavior"), torch.stack(rows).mean(0).tolist()))
        metrics["value_loss"] = torch.stack(losses).mean().item()
        metrics["replay_kl"] = rows[0][1].item()
        variance = self.returns.var(unbiased=False).clamp_min(1e-8)
        metrics["explained_variance"] = (1 - (self.returns - self.values).var(unbiased=False) / variance).item()
        if metrics["kl"] > 2.0 * target_kl:
            self.learning_rate = max(self.learning_rate / 1.5, 1e-6)
        elif metrics["kl"] < 0.5 * target_kl:
            self.learning_rate = min(self.learning_rate * 1.5, 1e-4)
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate
        st.clear()
        return metrics
