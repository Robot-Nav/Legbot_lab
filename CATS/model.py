# SPDX-License-Identifier: Apache-2.0
"""Dense proprioceptive student, privileged teacher and shared action decoder."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


HISTORY, OBS, ACTIONS = 6, 57, 16
FEATURES = OBS - 4
LATENT = 32


def _mlp(inputs, outputs, hidden):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.ELU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


def proprioception(h):
    # Omit wrapped wheel angles from every student path, including the decoder.
    return torch.cat((h[..., :21], h[..., 25:]), dim=-1)


class Encoding(NamedTuple):
    latent: torch.Tensor
    weights: torch.Tensor
    gate: torch.Tensor
    feedback: torch.Tensor
    physical: torch.Tensor


class TemporalRouter(nn.Module):
    """Two motion groups with two dense features per group."""

    def __init__(self, leg_scale, wheel_scale, wheel_sign, mirror_sign):
        super().__init__()
        self.register_buffer("target_scale", torch.tensor((*leg_scale, *([.05 * wheel_scale] * 4))))
        self.register_buffer("wheel_sign", wheel_sign.reshape(4).float())
        self.register_buffer("right_leg", mirror_sign[3:6].float())
        self.temporal = nn.GRU(53, 32, batch_first=True)
        self.route = nn.Linear(32, 5)
        self.feedback = _mlp(12, 1, (32, 16))
        # Start close to equal use while keeping nonzero gradients to the temporal features.
        nn.init.orthogonal_(self.route.weight, gain=.1)
        nn.init.zeros_(self.route.bias)
        nn.init.zeros_(self.feedback[-1].bias)

    def bilateral(self, h, error):
        wheels = h[..., 37:41] * self.wheel_sign
        speed = wheels[..., :2]
        slip = error[..., 12:14] * self.wheel_sign[:2]
        pairs = torch.stack((speed, slip, speed - wheels[..., 2:]), dim=-1)
        q = error[..., :6].unflatten(-1, (2, 3))
        dq = h[..., 25:31].unflatten(-1, (2, 3))
        leg = torch.cat((q, dq), -1)
        leg = torch.stack((leg[:, :, 0], leg[:, :, 1] * self.right_leg.repeat(2)), dim=2)
        body = torch.stack((h[..., 6], h[..., 1], h[..., 3]), dim=-1)
        x = torch.cat((pairs, leg, body.unsqueeze(2).expand(-1, -1, 2, -1)), -1)
        # Smooth maximum retains evidence from either side.
        side = self.feedback(x).squeeze(-1)
        return torch.logsumexp(side, dim=2) - math.log(2.)

    def forward(self, h):
        measured = torch.cat((h[..., 9:21], h[..., 37:41]), dim=-1)
        error = h[..., 41:57] * self.target_scale - measured
        features = torch.cat((h[..., :21], h[..., 25:41], error), dim=-1)
        states, _ = self.temporal(features)
        # Finite causal smoothing, recomputed from the same window in PPO and inference.
        scores = self.route(states[:, -2:])
        scores = .25 * scores[:, 0] + .75 * scores[:, 1]
        onset = self.bilateral(h[:, -2:], error[:, -2:])
        feedback = .25 * onset[:, :1] + .75 * onset[:, 1:]
        gate = scores[:, :1] + F.softplus(feedback) - math.log(2.)
        return scores[:, 1:].reshape(-1, 2, 2), gate, feedback

    @staticmethod
    def weights(scores, gate):
        # logsigmoid avoids subtracting two nearly equal numbers in the tails.
        groups = torch.cat((F.logsigmoid(-gate), F.logsigmoid(gate)), dim=1)
        return (groups.unsqueeze(-1) + F.log_softmax(scores, dim=-1)).exp().flatten(1)


class StudentMoEEncoder(nn.Module):
    """All four experts contribute features in the same latent space."""

    def __init__(self, physical_size, leg_scale, wheel_scale, wheel_sign, mirror_sign):
        super().__init__()
        self.history = nn.GRU(FEATURES, 96, batch_first=True)
        self.physical = nn.Linear(96, physical_size)
        self.experts = nn.ModuleList(_mlp(96, LATENT, (64,)) for _ in range(4))
        self.router = TemporalRouter(leg_scale, wheel_scale, wheel_sign, mirror_sign)

    def forward(self, history):
        _, state = self.history(proprioception(history))
        features = state[-1]
        scores, gate, feedback = self.router(history)
        weights = self.router.weights(scores, gate)
        experts = torch.stack([expert(features) for expert in self.experts], dim=1)
        mixed = (weights.unsqueeze(-1) * experts).sum(dim=1)
        # Bound the gain near cancellation of opposing expert features.
        latent = mixed * torch.rsqrt(mixed.square().sum(-1, keepdim=True) + 1.e-4)
        return Encoding(latent, weights, gate, feedback, self.physical(features))


class ActionDecoder(nn.Module):
    """A single learned residual around the differential-drive wheel reference."""

    def __init__(self, wheel_gain, axle_y):
        super().__init__()
        self.register_buffer("wheel_gain", wheel_gain.reshape(4).float())
        self.register_buffer("axle_y", axle_y.reshape(4).float())
        self.net = _mlp(FEATURES + LATENT, ACTIONS, (256, 128, 64))
        nn.init.orthogonal_(self.net[-1].weight, gain=.1)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, frame, latent):
        residual = self.net(torch.cat((proprioception(frame), latent), dim=-1))
        wheels = (frame[:, 6:7] - frame[:, 8:9] * self.axle_y) * self.wheel_gain
        return torch.cat((residual[:, :12], residual[:, 12:] + wheels), -1).clamp(-5., 5.)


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
    """Only forward(history) is needed to run the student."""

    def __init__(self, privileged_size, collision_size, leg_scale, wheel_scale, wheel_gain, axle_y, mirror_sign):
        super().__init__()
        self.collision_size = collision_size
        self.student = StudentMoEEncoder(7 + collision_size, leg_scale, wheel_scale,
                                        wheel_gain.sign(), mirror_sign)
        self.teacher = _mlp(privileged_size, LATENT, (128, 64))
        self.decoder = ActionDecoder(wheel_gain, axle_y)
        self.reference = _mlp(FEATURES, LATENT, (96, 64))
        self.prototypes = nn.Parameter(torch.randn(32, LATENT))
        self.reward_critic = _mlp(OBS + privileged_size, 1, (256, 128, 64))
        self.cost_critic = _mlp(OBS + privileged_size, 2, (256, 128, 64))
        self.register_buffer("initial_std", torch.full((ACTIONS,), .2))
        self.log_std = nn.Parameter(self.initial_std.log())

    def action_std(self):
        return 2. * self.initial_std * torch.sigmoid(self.log_std - self.initial_std.log())

    def forward(self, history):
        """Student inference. [batch, 6, 57] -> [batch, 16]."""
        return self.decoder(history[:, -1], self.student(history).latent)

    def policy(self, history, privileged, teacher_mask):
        encoded = self.student(history)
        teacher = F.normalize(self.teacher(privileged), dim=-1)
        latent = torch.where(teacher_mask[:, None], teacher, encoded.latent)
        return self.decoder(history[:, -1], latent), encoded, teacher

    def values(self, frame, privileged):
        state = torch.cat((frame, privileged), dim=-1)
        return torch.cat((self.reward_critic(state), self.cost_critic(state)), dim=-1)

    def predict_loss(self, encoded, labels, following, done, contact):
        n = self.collision_size
        velocity, collisions, wheel = encoded.physical.split((3, n, 4), dim=-1)
        prediction = (
            F.mse_loss(velocity, labels[:, :3])
            + F.binary_cross_entropy_with_logits(collisions, labels[:, 3:3 + n])
            + F.mse_loss(wheel, labels[:, 3 + n:7 + n])
        )
        # Only within-episode pairs without recent contact teach next-frame prediction.
        valid = ~(done | contact)
        predicted = encoded.latent[valid]
        if len(predicted) < 2:
            return prediction
        target = self.reference(proprioception(following[valid]))
        prototypes = F.normalize(self.prototypes, dim=-1)
        current = predicted @ prototypes.T
        future = F.normalize(target, dim=-1) @ prototypes.T
        contrast = -.5 * (
            (balanced_codes(future) * F.log_softmax(current / .10, dim=-1)).sum(dim=-1).mean()
            + (balanced_codes(current) * F.log_softmax(future / .10, dim=-1)).sum(dim=-1).mean()
        )
        return prediction + contrast * valid.float().mean()
