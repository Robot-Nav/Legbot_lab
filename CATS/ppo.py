# SPDX-License-Identifier: Apache-2.0
"""Concurrent teacher/student rollouts, staged expert optimization and constrained PPO."""
from copy import deepcopy

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from . import APPROACH, FRONT, REAR, DECK, DOWN
from .model import CATS, HISTORY, OBS

STAGES = ("experts", "gate", "joint")


def guide_weight(iteration, expert_steps):
    """Remove the transient lift reference by the end of expert practice."""
    return max(0., 1. - (iteration - 1) / expert_steps) if expert_steps else 0.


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


def mirror_loss(model, history, encoded, mean, reflection, valid):
    """Compare the complete decoded actions, allowing experts to exchange roles."""
    fi, fs, ai, signs = reflection
    mirrored = history.index_select(-1, fi) * fs
    other = model.student(mirrored)
    actions = model.decoder(mirrored[:, -1], other.latent)
    delta = (actions - mean.index_select(-1, ai) * signs) / model.initial_std
    distance = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none").mean(1)
    difference = encoded.gate.sigmoid() - other.gate.sigmoid()
    symmetry = .5 * (encoded.gate - other.gate) * difference.detach()
    return masked_avg(distance + .5 * symmetry.flatten(), valid)


def load_balance(weights, students):
    """Balance siblings in the batch without prescribing the fraction of climbs."""
    usage = (weights * students[:, None]).sum(0) / students.sum().clamp_min(1)
    grouped = usage.reshape(2, 2)
    return (grouped - grouped.mean(1, keepdim=True)).square().sum()


def temporal_loss(model, history, following, mean, done, students):
    # Pair each row with its own successor, even after the rollout was shuffled.
    same_command = (history[:, -1, 6:9] == following[:, 6:9]).all(1)
    valid = students & ~done & same_command
    subsequent = torch.cat((history[valid, 1:], following[valid, None]), dim=1)
    if not len(subsequent):
        return mean.new_zeros(())
    delta = (model(subsequent) - mean[valid]) / model.initial_std
    return F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=.25)


def reward_advantage(gain, yaw, task):
    """Compare successful and failed attempts on the same task, retaining their sampling share."""
    magnitude = yaw.abs()
    groups = (
        task.flat & (magnitude == 0),
        task.flat & (magnitude > 0) & (magnitude < .35),
        task.flat & (magnitude >= .35),
        task.down & ~task.stairs,
        task.stairs,
        task.compound,
        task.phase.ascent & ~task.compound,
    )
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


def parameter_group(name):
    if name.startswith(("reward_critic.", "cost_critic.")):
        return "critics"
    if name.startswith("student.router.feedback."):
        return "feedback"
    if name.startswith("student.router."):
        return "router"
    if name.startswith("teacher."):
        return "teacher"
    return "policy"


class Replay:
    """Online, phase-balanced replay. Only on-policy observations can label transfer onset."""
    def __init__(self, device, capacity=2048):
        self.capacity = capacity
        self.data = {k: torch.empty(0, HISTORY, OBS, device=device) for k in (APPROACH, REAR, DECK)}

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
                _, logits, _ = router(h)
                losses.append(F.softplus(-logits if k == REAR else logits).mean())
        return sum(losses) / max(1, len(losses))


class Trainer:
    def __init__(self, task, args, saved=None):
        self.task, self.args = task, args
        dev = task.device
        self.reflection = task.reflection
        self.model = CATS(task.privileged.shape[1], task.collision_size, task.leg_scale,
                          task.wheel_scale, task.wheel_gain, task.axle_y, self.reflection[3]).to(dev)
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
        return dict(version=8, iteration=self.iteration, model=self.model.state_dict(),
                    optimizer=self.opt.state_dict(), replay=self.replay.data, average=self.average,
                    curriculum=self.task.curriculum_state(),
                    reference=None if self.reference is None else self.reference.state_dict(),
                    config={k: v for k, v in vars(self.args).items()
                            if k not in {"resume", "output", "iterations", "device", "save_every"}})

    def schedule(self):
        phase = stage(self.iteration, self.args.stages)
        if phase == 2 and self.reference is None:
            self.reference = deepcopy(self.model).eval().requires_grad_(False)
        self.task.transfer.guide = guide_weight(self.iteration, self.args.stages[0])
        for group in self.opt.param_groups:
            name = group["name"]
            gate = name in ("router", "feedback")
            # Dense experts and their router learn together. The middle phase
            # holds the representation and decoder fixed for routing refinement.
            enabled = phase != 1 or name == "critics" or gate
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
        batch["adv"] = reward_advantage(advantage[..., 0].flatten(), data["history"][:, :, -1, 8], task)
        return batch, gap

    def retention(self, h, mean, gate, b):
        """Retain student motion at the start of joint tuning, leaving transfers free."""
        drive = b["owner"]
        with torch.no_grad():
            frozen = self.reference.student(h)
            target = self.reference.decoder(h[:, -1], frozen.latent)
        forward = drive & (h[:, -1, 6] > .25) & (h[:, -1, 8].abs() < .20)
        # Leave thigh targets free to adjust wheel lead on straight approaches.
        target[forward, 1:12:3] = mean[forward, 1:12:3].detach()
        delta = (mean - target) / self.model.initial_std
        action = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none").mean(1)
        error = (gate.sigmoid() - frozen.gate.sigmoid()).square().flatten()
        motion = b["flat"] | (b["stage"] == DOWN)
        selected = ~b["teacher"] & motion
        approach = ~b["teacher"] & ~motion & drive & b["valid"]
        return masked_avg(action + .1 * error, selected) + masked_avg(action, approach)

    def loss(self, b, gap, phase):
        model = self.model
        h, priv, teacher = b["history"], b["priv"], b["teacher"]
        mean, encoded, teacher_latent = model.policy(h, priv, teacher)
        dist = Normal(mean, model.action_std())
        ratio = (dist.log_prob(b["action"]).sum(1)-b["logp"]).exp()
        clipped = ratio.clamp(.8, 1.2)
        reward = torch.minimum(ratio*b["adv"], clipped*b["adv"]).mean()
        penalty = p3o_penalty(ratio, clipped, b["cost"], gap, b["roles"])
        regression = F.mse_loss(model.values(h[:, -1], priv), b["returns"])
        total = -reward + self.args.penalty*penalty + .5*regression - .002*dist.entropy().sum(-1).mean()
        students = ~teacher
        alignment = 1. - F.cosine_similarity(encoded.latent, teacher_latent.detach())
        # Before contact the teacher can see an obstacle that the student cannot infer.
        total = total + masked_avg(alignment, students & b["contact"])
        total = total + self.args.balance * load_balance(encoded.weights, students)
        if self.args.smoothness:
            total = total + self.args.smoothness * temporal_loss(
                model, h, b["following"], mean, b["done"], students,
            )
        if phase != 1:
            total = total + model.predict_loss(encoded, priv, b["following"], b["done"], b["contact"])
        if phase == 2:
            total = total + self.retention(h, mean, encoded.gate, b)
        straight = b["owner"] & (h[:, -1, 8] == 0.)
        speed = h[:, -1, 6:7] * model.decoder.wheel_gain
        total = total + .25 * masked_avg((mean[:, -4:] - speed).square().mean(1), straight)

        stage_id, valid = b["stage"], b["valid"] & students
        pos, neg = feedback_labels(stage_id, valid, b["onset"])
        supervised = phase_loss(encoded.gate, stage_id, valid)
        supervised += phase_loss(encoded.feedback, stage_id, pos | neg)
        supervised += flat_gate_loss(encoded.gate, b["flat"] & students & ~b["start"])
        supervised += self.replay.gate_loss(model.student.router)
        symmetry = mirror_loss(model, h, encoded, mean, self.reflection, valid)
        return total + .1 * supervised + .02 * symmetry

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
