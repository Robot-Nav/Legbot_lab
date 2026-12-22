# SPDX-License-Identifier: Apache-2.0
"""CATS V7. Concurrent teacher and student with a proprioceptive router."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .robot import HALF_TRACK, LEG_SCALE, RADIUS, WHEEL_SCALE


HISTORY = 6
OBS = 57
ACTIONS = 16
LATENT = 24


def _mlp(inputs, outputs, hidden):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.ELU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


class DriveExpert(nn.Module):
    """Learn 24 tied coefficients, starting from differential wheel speeds."""

    def __init__(self):
        super().__init__()
        gains = torch.zeros(24)
        gains[0] = 1. / RADIUS
        gains[1] = HALF_TRACK / RADIUS
        self.p = nn.Parameter(gains)
        # FL, FR, RL, RR. Left and right hips have opposite offsets.
        pair = torch.cat((torch.eye(3), torch.diag(torch.tensor([-1., 1., 1.]))), dim=1)
        self.register_buffer("leg", torch.block_diag(pair, pair))
        self.register_buffer("axles", torch.tensor([1., 1., -1., -1.]))
        self.register_buffer("turn", torch.tensor([-1., 1., -1., 1.]))
        self.register_buffer("scales", torch.tensor(LEG_SCALE, dtype=torch.float32))

    def forward(self, history):
        p, h = self.p, history[:, -1]
        x, w = h[:, 6:7], h[:, 8:9]
        gyro = 4. * history[:, -3:, 2:3].mean(1)
        strength = torch.tanh(w.abs() * 10.)
        yaw = (
            p[1] * w
            + p[2] * torch.tanh(4. * w)
            + p[3] * torch.tanh(14. * w)
            + p[4] * (w - gyro)
            + p[17] * w * self.axles
            + p[19] * x.abs() * w
        )
        v = (
            p[0] * x
            + p[13] * x * strength
            + p[14] * w.abs()
            + p[15] * strength
            + p[16] * 4. * h[:, 1:2]
            + p[18] * x * self.axles
        )
        leg = (
            p[5:11] @ self.leg
            + p[20] * w.abs() * (self.leg[1] - self.leg[4])
            + p[21] * x * self.leg[1]
            + p[22] * x * self.leg[4]
            + p[23] * h[:, 3:4] * (self.leg[2] - self.leg[5])
            - p[11] * h[:, 9:21]
            - p[12] * h[:, 25:37]
        )
        wheels = (v + yaw * self.turn) / WHEEL_SCALE
        return torch.cat((leg / self.scales, wheels), dim=1).clamp(-5., 5.)


class TemporalRouter(nn.Module):
    """Combine the history gate, GRU response and shared left/right onset evidence."""

    def __init__(self):
        super().__init__()
        self.net = _mlp(HISTORY * 37, 1, (96, 48))
        self.register_buffer("center", torch.zeros(37))
        self.register_buffer("scale", torch.ones(37))
        self.register_buffer("target_scale", torch.tensor((*LEG_SCALE, *([.05 * WHEEL_SCALE] * 4))))
        self.temporal = nn.GRU(53, 32, batch_first=True)
        self.response = nn.Linear(32, 1)
        self.feedback = _mlp(HISTORY * 12, 1, (32,))
        self.register_buffer("side_sign", torch.tensor([1., 1., 1., -1., 1., 1., -1., 1., 1.]))
        for head in (self.net[-1], self.response, self.feedback[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    @staticmethod
    def features(h):
        # Exclude absolute wheel phase from the gate.
        return torch.cat((h[..., :21], h[..., 25:41]), dim=-1)

    @torch.no_grad()
    def calibrate(self, h):
        x = self.features(h)
        self.center.copy_(x.mean((0, 1)))
        self.scale.copy_(x.std((0, 1)).clamp_min(.06))

    def feedback_logits(self, h):
        speed = h[..., 37:39]
        diff = speed - h[..., 39:41]
        slip = h[..., 53:55] * self.target_scale[12:14] - speed
        qerr = h[..., 41:47] * self.target_scale[:6] - h[..., 9:15]
        sides = torch.cat((torch.stack((speed, slip, diff), dim=-1),
                           qerr.unflatten(-1, (2, 3)), h[..., 25:31].unflatten(-1, (2, 3))), dim=-1)
        # Mirror the right hip error and velocity. Forward wheel speeds share a sign.
        x = torch.stack((sides[:, :, 0], sides[:, :, 1] * self.side_sign), dim=1)
        body = torch.stack((h[..., 6], h[..., 1], h[..., 3]), dim=-1)
        features = torch.cat((x, body[:, None].expand(-1, 2, -1, -1)), dim=-1)
        return self.feedback(features.flatten(2)).amax(dim=1)

    def forward(self, h):
        normalized = ((self.features(h) - self.center) / self.scale).clamp(-6., 6.)
        measured = torch.cat((h[..., 9:21], h[..., 37:41]), dim=-1)
        error = h[..., 41:57] * self.target_scale - measured
        _, hidden = self.temporal(torch.cat((normalized, error), dim=-1))
        logits = self.net(normalized.flatten(1)) + self.response(hidden[-1])
        return logits + (F.softplus(self.feedback_logits(h)) - math.log(2.))


class ClimbTeacher(nn.Module):
    def __init__(self, privileged_size):
        super().__init__()
        self.encoder = _mlp(privileged_size, LATENT, (128, 64))

    def forward(self, privileged):
        return F.normalize(self.encoder(privileged), dim=-1)


@torch.no_grad()
def balanced_codes(logits):
    """Sinkhorn assignments with uniform sample and prototype marginals."""
    assignments = torch.exp((logits.float() - logits.float().amax()) / .05).T
    assignments /= assignments.sum().clamp_min(1e-12)
    prototypes, examples = assignments.shape
    for _ in range(3):
        assignments /= assignments.sum(dim=1, keepdim=True).clamp_min(1e-12) * prototypes
        assignments /= assignments.sum(dim=0, keepdim=True).clamp_min(1e-12) * examples
    return (assignments * examples).T


class CATS(nn.Module):
    """The student acts on six proprioceptive frames. Only training uses privileged states."""

    def __init__(self, privileged_size, collision_size):
        super().__init__()
        self.collision_size = collision_size
        self.physical_size = 3 + collision_size + 4
        self.encoder = nn.Sequential(nn.Linear(OBS, 96), nn.ELU())
        self.gru = nn.GRU(96, 96, batch_first=True)
        self.estimator = nn.Linear(96, self.physical_size + LATENT)
        self.reference = _mlp(OBS, LATENT, (96, 64))
        self.prototypes = nn.Parameter(torch.randn(32, LATENT))
        self.actor = _mlp(OBS + self.estimator.out_features, ACTIONS, (256, 128, 64))
        self.teacher = ClimbTeacher(privileged_size)
        self.drive = DriveExpert()
        self.router = TemporalRouter()
        self.reward_critic = _mlp(OBS + privileged_size, 1, (256, 128, 64))
        self.cost_critic = _mlp(OBS + privileged_size, 2, (256, 128, 64))
        self.register_buffer("initial_std", torch.full((ACTIONS,), .2))
        self.log_std = nn.Parameter(self.initial_std.log())

    def action_std(self):
        return 2. * self.initial_std * torch.sigmoid(self.log_std - self.initial_std.log())

    def estimate(self, history):
        _, hidden = self.gru(self.encoder(history))
        return self.estimator(hidden[-1])

    def _student_features(self, estimate):
        velocity, contacts, clearance, latent = estimate.split((3, self.collision_size, 4, LATENT), dim=-1)
        return torch.cat((velocity, contacts.sigmoid(), clearance, F.normalize(latent, dim=-1)), dim=-1)

    def terrain(self, history):
        features = self._student_features(self.estimate(history).detach())
        return self.actor(torch.cat((history[:, -1], features), dim=-1)).clamp(-5., 5.)

    def mix_experts(self, history, terrain, owner=None):
        drive = self.drive(history)
        if owner is not None:
            # During optimization, route gradients while retaining the sampled policy.
            drive = torch.where(owner[:, None], drive, drive.detach())
            terrain = torch.where(owner[:, None], terrain.detach(), terrain)
        return drive + self.router(history).sigmoid() * (terrain - drive)

    def forward(self, history):
        """Student inference. [batch, 6, 57] -> [batch, 16]."""
        return self.mix_experts(history, self.terrain(history))

    def policy(self, history, privileged, teacher_mask, owner=None):
        estimate = self.estimate(history)
        teacher_latent = self.teacher(privileged)
        teacher = torch.cat((privileged[:, :self.physical_size], teacher_latent), dim=-1)
        student = self._student_features(estimate.detach())
        features = torch.where(teacher_mask[:, None], teacher, student)
        terrain = self.actor(torch.cat((history[:, -1], features), dim=-1)).clamp(-5., 5.)
        return self.mix_experts(history, terrain, owner), estimate, teacher_latent

    def values(self, frame, privileged):
        state = torch.cat((frame, privileged), dim=-1)
        return torch.cat((self.reward_critic(state), self.cost_critic(state)), dim=-1)

    def predict_loss(self, estimate, labels, next_frame, valid, teacher_latent, contact_in_history):
        n = self.collision_size
        velocity, collisions, wheel, latent = estimate.split((3, n, 4, LATENT), dim=-1)
        prediction = (
            F.mse_loss(velocity, labels[:, :3])
            + F.binary_cross_entropy_with_logits(collisions, labels[:, 3:3 + n])
            + F.mse_loss(wheel, labels[:, 3 + n:7 + n])
        )
        alignment = 1. - F.cosine_similarity(latent, teacher_latent.detach())
        prediction = prediction + (alignment * contact_in_history).mean()
        # Without tactile evidence, predict the next frame within the same episode.
        valid = valid & ~contact_in_history
        predicted = latent[valid]
        if not len(predicted):
            return prediction
        target = self.reference(next_frame[valid])
        prototypes = F.normalize(self.prototypes, dim=-1)
        current = F.normalize(predicted, dim=-1) @ prototypes.T
        future = F.normalize(target, dim=-1) @ prototypes.T
        contrast = -.5 * (
            (balanced_codes(future) * F.log_softmax(current / .10, dim=-1)).sum(dim=-1).mean()
            + (balanced_codes(current) * F.log_softmax(future / .10, dim=-1)).sum(dim=-1).mean()
        )
        return prediction + contrast * valid.float().mean()
