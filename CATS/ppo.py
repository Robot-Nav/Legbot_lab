# SPDX-License-Identifier: Apache-2.0
"""Concurrent teacher/student rollouts, staged expert optimization and constrained PPO."""
from copy import deepcopy
from types import SimpleNamespace

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from .course import APPROACH, FRONT, REAR, DECK, DOWN, guide_weight
from .model import CATS
from .robot import RADIUS, WHEEL_SCALE
from .task import CONTACTS

STAGES = ("experts", "gate", "joint")


def stage(iteration, lengths):
    return int(iteration > lengths[0]) + int(iteration > sum(lengths))


def masked_avg(values, mask):
    return (values*mask).sum() / mask.sum().clamp_min(1)


def phase_loss(logits, stage, valid):
    """Give each observed phase equal weight, omitting unlabelled transitions and descents."""
    labels = torch.arange(4, device=logits.device)
    masks = (stage[:, None] == labels) & valid[:, None]
    target = ((stage == FRONT) | (stage == REAR)).float()
    losses = F.binary_cross_entropy_with_logits(logits.flatten(), target, reduction="none")
    count = masks.sum(0)
    means = (masks * losses[:, None]).sum(0) / count.clamp_min(1)
    return means.sum() / (count > 0).sum().clamp_min(1)


def feedback_labels(stage, valid, onset):
    # Small steps still teach the main gate. The onset branch only receives
    # positive labels from clean, wheel-first high-platform approaches.
    return valid & (stage == FRONT) & onset, valid & ((stage == APPROACH) | (stage == DECK))


def flat_gate_loss(logits, student_flat):
    """Penalize false transfer on student drives, including brief unloaded transients."""
    z = logits.flatten()
    # Continuous weighting emphasizes mistakes without training to a scoring threshold.
    return masked_avg(F.softplus(z) * z.detach().sigmoid(), student_flat)


def v7_mirror_losses(model, history, reflection, stage, valid, phase):
    """Balance online left/right consistency by physical phase, with no new policy inputs."""
    fi, fs, ai, signs = reflection
    pair = torch.cat((history, history.index_select(-1, fi) * fs))
    masks = valid[:, None] & (stage[:, None] == torch.arange(4, device=stage.device))

    def balanced(values, selected):
        counts = selected.sum(0)
        means = (values[:, None] * selected).sum(0) / counts.clamp_min(1)
        return means.sum() / (counts > 0).sum().clamp_min(1)

    transfer = gate = history.new_zeros(())
    if phase != 1:
        # Compare terrain actions before blending. Otherwise the gate could
        # erase asymmetry simply by downweighting the climbing expert.
        left, right = model.terrain(pair).chunk(2)
        error = (right - left.index_select(-1, ai) * signs) / model.initial_std
        distance = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mean(-1)
        transfer = balanced(distance, masks[:, 1:3])
    if phase != 0:
        # Match both gates to the opposite detached Bernoulli prediction.
        # The logit gradient stays informative for opposite saturated decisions.
        left, right = model.router(pair).flatten().chunk(2)
        gap = (left.sigmoid() - right.sigmoid()).detach()
        gate = balanced(.5 * (left - right) * gap, masks)
    return transfer, gate


def v7_reward_advantage(gain, yaw, motion, sequence):
    """Normalize each task once, retaining its sample share in the PPO surrogate."""
    # A global baseline followed by overrides for flat driving and stairs
    # leaves the ascent and single-step baselines dependent on the flat reward.
    # Use task slots, not contact labels: a successful transfer must still be
    # compared with failed attempts on the same task.
    magnitude = yaw.abs()
    ascent = ~motion.active
    groups = [
        motion.flat & (magnitude == 0),
        motion.flat & (magnitude > 0) & (magnitude < .35),
        motion.flat & (magnitude >= .35),
        motion.down & ~motion.stairs,
        motion.stairs,
    ]
    if sequence is not None:
        groups.append(sequence.slots)
        ascent = ascent & ~sequence.slots
    groups.append(ascent)
    normalized = torch.zeros_like(gain)
    for group in groups:
        mask = group.expand_as(yaw).flatten()
        count = mask.sum().clamp_min(1)
        centered = gain - (gain * mask).sum() / count
        spread = ((centered.square() * mask).sum() / count).sqrt().clamp_min(1e-5)
        normalized = torch.where(mask, centered / spread, normalized)
    return normalized


def generalized_advantage(signals, values, done, tail, gamma, gae):
    gains = torch.empty_like(values)
    carry = torch.zeros_like(tail)
    for step in range(len(values) - 1, -1, -1):
        live = (~done[step, :, None]).float()
        delta = signals[step] + gamma * live * tail - values[step]
        carry = delta + gamma * gae * live * carry
        gains[step] = carry
        tail = values[step]
    return gains


def completed_cost_by_role(cost, done, roles, running, discount, gamma, previous):
    """Measure discounted costs of complete episodes across rollout boundaries (student, teacher)."""
    episode_totals = torch.empty_like(cost)
    for step in range(len(cost)):
        running.add_(discount[:, None] * cost[step])
        episode_totals[step].copy_(running)
        running.masked_fill_(done[step, :, None], 0.0)
        discount.mul_(gamma).masked_fill_(done[step], 1.0)
    finished = (done[:, :, None] & roles).flatten(0, 1).to(cost.dtype)
    counts = finished.sum(dim=0)
    sums = finished.T @ episode_totals.flatten(0, 1)
    averages = sums / counts[:, None].clamp_min(1)
    return torch.where(counts[:, None] > 0, averages, previous), counts


def normalize_cost_advantage(advantage, budget_gap, samples):
    """Apply N-P3O's cost normalization and retain the budget in the same units."""
    weights = samples[:, None]
    count = weights.sum().clamp_min(1)
    mean = (advantage * weights).sum(dim=0) / count
    centered = advantage - mean
    spread = ((centered.square() * weights).sum(dim=0) / count).sqrt().clamp_min(1e-6)
    return centered / spread, (budget_gap + mean) / spread


def p3o_penalty(ratio, clipped, advantage, budget_gap, samples=None):
    clipped_cost = torch.maximum(ratio[:, None] * advantage, clipped[:, None] * advantage)
    if samples is None:
        surrogate = clipped_cost.mean(dim=0)
        return (surrogate + budget_gap).clamp_min(0.0).sum()
    if samples.ndim == 2:
        # Each role must meet each limit. Apply the hinge before averaging across roles.
        counts = samples.sum(dim=0)
        by_role = samples.to(advantage.dtype).T @ clipped_cost / counts[:, None].clamp_min(1)
        present = counts > 0
        penalties = (by_role + budget_gap).clamp_min(0.0).sum(dim=-1)
        return (penalties * present).sum() / present.sum().clamp_min(1)
    count = samples.sum()
    surrogate = (clipped_cost * samples[:, None]).sum(dim=0) / count.clamp_min(1)
    return (surrogate + budget_gap).clamp_min(0.0).sum() * (count > 0)


def mirror(device):
    # Angular velocity is an axial vector. Gravity and velocity are polar vectors.
    perm = torch.tensor([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14], device=device)
    signs = torch.tensor([-1., 1., 1.] * 4 + [1.] * 4, device=device)
    fi = torch.cat((torch.arange(9, device=device), perm+9, perm+25, perm+41))
    fs = torch.cat((signs.new_tensor([-1., 1., -1., 1., -1., 1., 1., -1., -1.]), signs.repeat(3)))
    return fi, fs, perm, signs


def parameter_group(name):
    if name.startswith(("reward_critic.", "cost_critic.")):
        return "critics"
    if name.startswith("router.feedback."):
        return "feedback"
    if name.startswith("router."):
        return "router"
    if name.startswith("teacher."):
        return "teacher"
    return "policy"


class Replay:
    """Online, phase-balanced replay. Only on-policy observations can label transfer onset."""
    def __init__(self, device, capacity=2048):
        self.capacity = capacity
        self.data = {k: torch.empty(0, 6, 57, device=device) for k in (APPROACH, REAR, DECK)}

    def add(self, batch):
        for k, previous in self.data.items():
            select = batch["valid"] & ~batch["teacher"] & (batch["stage"] == k)
            fresh = batch["history"][select]
            if len(fresh) > self.capacity // 2:
                fresh = fresh[torch.randperm(len(fresh), device=fresh.device)[:self.capacity//2]]
            self.data[k] = torch.cat((previous, fresh))[-self.capacity:].clone()

    def gate_loss(self, router):
        losses = []
        for k, frames in self.data.items():
            if len(frames):
                h = frames[torch.randint(len(frames), (64,), device=frames.device)]
                logits = router(h)
                losses.append(F.softplus(-logits if k == REAR else logits).mean())
        return sum(losses) / max(1, len(losses))


class Trainer:
    def __init__(self, task, args, saved=None):
        self.task, self.args = task, args
        dev = task.device
        self.model = CATS(task.privileged.shape[1], CONTACTS).to(dev)
        self.reflection = mirror(dev)
        self.replay = Replay(dev)
        groups = {}
        for name, p in self.model.named_parameters():
            groups.setdefault(parameter_group(name), []).append(p)
        self.opt = torch.optim.Adam([dict(params=v, name=k) for k, v in groups.items()], lr=args.lr)
        self.gamma = .99
        self.budget = task.weight.new_tensor([args.motor_budget, args.contact_budget])
        # Each task and role tracks independent discounted return constraints.
        self.roles = torch.stack([mask & (task.teacher == teacher) for mask in
                                  (task.flat, task.phase.ascent, task.down) for teacher in (False, True)], 1)
        self.running = task.weight.new_zeros(len(task.ids), 2)
        self.discount = torch.ones_like(task.weight)
        self.average = self.budget.repeat(self.roles.shape[1], 1)
        self.iteration = 0
        self.reference = None
        if saved:
            self.model.load_state_dict(saved["model"])
            self.opt.load_state_dict(saved["optimizer"])
            self.replay.data = saved["replay"]
            self.average = saved["average"]
            self.iteration = saved["iteration"]
            if saved["reference"] is not None:
                self.reference = deepcopy(self.model).eval().requires_grad_(False)
                self.reference.load_state_dict(saved["reference"])

    def checkpoint(self):
        return dict(version=7, iteration=self.iteration, model=self.model.state_dict(),
                    optimizer=self.opt.state_dict(), replay=self.replay.data, average=self.average,
                    curriculum=self.task.curriculum_state(),
                    reference=None if self.reference is None else self.reference.state_dict(),
                    config={k: v for k, v in vars(self.args).items()
                            if k not in {"resume", "output", "iterations", "device", "save_every"}})

    def schedule(self):
        phase = stage(self.iteration, self.args.stages)
        if self.iteration == self.args.stages[0] + 1:
            # The frozen gate starts at 0.5, so calibration cannot change expert rollouts.
            samples = torch.cat(list(self.replay.data.values()))
            if len(samples):
                self.model.router.calibrate(samples)
        if phase == 2 and self.reference is None:
            self.reference = deepcopy(self.model).eval().requires_grad_(False)
        self.task.transfer.guide = guide_weight(self.iteration, self.args.stages[0])
        for group in self.opt.param_groups:
            name = group["name"]
            gate = name in ("router", "feedback")
            enabled = name == "critics" or phase == 2 or gate == (phase == 1)
            rate = .2 if phase == 2 and name != "critics" else 1.
            group["lr"] = self.args.lr * rate * (2. if name == "feedback" else 1.)
            for p in group["params"]:
                p.requires_grad_(enabled)
        return phase

    @torch.no_grad()
    def collect(self):
        task, model = self.task, self.model
        steps = []
        for _ in range(self.args.steps):
            # Freeze labels at decision time. Feedback measured during step t can
            # supervise the next decision, but never the action that caused it.
            row = {k: v.clone() for k, v in task.labels().items()}
            h, priv = task.history, task.privileged
            mean, _, _ = model.policy(h, priv, task.teacher)
            distribution = Normal(mean, model.action_std())
            raw = distribution.sample()
            row.update(history=h, priv=priv, action=raw, value=model.values(h[:, -1], priv),
                       logp=distribution.log_prob(raw).sum(1))
            signals, done = task.step(raw)
            row.update(signals=signals, done=done, following=task.history[:, -1])
            steps.append(row)

        data = {k: torch.stack([r[k] for r in steps]) for k in steps[0]}
        signals, done = data["signals"], data["done"]
        tail = model.values(task.history[:, -1], task.privileged)
        advantage = generalized_advantage(signals, data["value"], done, tail, self.gamma, .95)
        data["returns"] = advantage + data["value"]
        roles = self.roles.expand(len(steps), -1, -1)
        self.average, _ = completed_cost_by_role(signals[..., 1:], done, roles, self.running,
                                                  self.discount, self.gamma, self.average)
        gap = (1.-self.gamma)*(self.average-self.budget)
        costs = advantage[..., 1:].flatten(0, 1)
        normalized = torch.zeros_like(costs)
        for i, mask in enumerate(roles.flatten(0, 1).T):
            scaled, gap[i] = normalize_cost_advantage(costs, gap[i], mask)
            normalized[mask] = scaled[mask]
        data["roles"] = roles
        batch = {k: v.flatten(0, 1) for k,v in data.items()}
        batch["cost"] = normalized
        batch["adv"] = v7_reward_advantage(advantage[..., 0].flatten(), data["history"][:, :, -1, 8],
                                            SimpleNamespace(active=task.flat | task.down, flat=task.flat,
                                                            down=task.down, stairs=task.stairs),
                                            SimpleNamespace(slots=task.compound))
        return batch, gap

    def retention(self, h, mean, b):
        """Retain student motion at the start of joint tuning, leaving transfers free."""
        drive = b["owner"]
        with torch.no_grad():
            target = self.reference(h)
            gate = self.reference.router(h).sigmoid()
        forward = drive & (h[:, -1, 6] > .25) & (h[:, -1, 8].abs() < .20)
        # Leave thigh targets free to adjust wheel lead on straight approaches.
        target[forward, 1:12:3] = mean[forward, 1:12:3].detach()
        delta = (mean - target) / self.model.initial_std
        action = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none").mean(1)
        error = (self.model.router(h).sigmoid() - gate).square().flatten()
        motion = b["flat"] | (b["stage"] == DOWN)
        selected = ~b["teacher"] & motion
        approach = ~b["teacher"] & ~motion & drive & b["valid"]
        return masked_avg(action + .1 * error, selected) + masked_avg(action, approach)

    def loss(self, b, gap, phase):
        model = self.model
        h, priv, teacher = b["history"], b["priv"], b["teacher"]
        mean, estimate, latent = model.policy(h, priv, teacher, b["owner"])
        dist = Normal(mean, model.action_std())
        ratio = (dist.log_prob(b["action"]).sum(1)-b["logp"]).exp()
        clipped = ratio.clamp(.8, 1.2)
        reward = torch.minimum(ratio*b["adv"], clipped*b["adv"]).mean()
        penalty = p3o_penalty(ratio, clipped, b["cost"], gap, b["roles"])
        regression = F.mse_loss(model.values(h[:, -1], priv), b["returns"])
        total = -reward + self.args.penalty*penalty + .5*regression - .002*dist.entropy().sum(-1).mean()
        if phase != 1:
            terrain = (~b["owner"]).nonzero().flatten()
            if len(terrain):
                total = total + model.predict_loss(
                    estimate[terrain], priv[terrain], b["following"][terrain], ~b["done"][terrain],
                    latent[terrain], b["contact"][terrain],
                )
        if phase == 2:
            total = total + self.retention(h, mean, b)
        straight = b["owner"] & (h[:, -1, 8] == 0.)
        speed = h[:, -1, 6:7] / (RADIUS * WHEEL_SCALE)
        total = total + .25 * masked_avg((mean[:, -4:] - speed).square().mean(1), straight)
        stage_id, valid = b["stage"], b["valid"]
        if phase != 0:
            logits = model.router(h)
            pos, neg = feedback_labels(stage_id, valid, b["onset"])
            supervised = phase_loss(logits, stage_id, valid)
            supervised += phase_loss(model.router.feedback_logits(h), stage_id, pos | neg)
            supervised += flat_gate_loss(logits, b["flat"] & ~teacher & ~b["start"])
            supervised += self.replay.gate_loss(model.router)
            total = total + .1*supervised
        transfer, gate = v7_mirror_losses(model, h, self.reflection, stage_id, valid & ~teacher, phase)
        return total + .02*transfer + .01*gate

    def update(self):
        self.iteration += 1
        phase = self.schedule()
        batch, gap = self.collect()
        n = len(batch["history"])
        for _ in range(self.args.epochs):
            order = torch.randperm(n, device=self.task.device)
            for idx in order.split(self.args.batch_size):
                b = {k: v[idx] for k, v in batch.items()}
                loss = self.loss(b, gap, phase)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                for names in (("critics",), ("teacher",), ("policy", "router", "feedback")):
                    parameters = [p for g in self.opt.param_groups if g["name"] in names for p in g["params"]]
                    nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                self.opt.step()
        self.replay.add(batch)
        return STAGES[phase], batch["signals"][:, 0].mean().item()
