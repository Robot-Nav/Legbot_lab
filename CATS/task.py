# SPDX-License-Identifier: Apache-2.0
"""Batched body-frame commands, contact rewards and partial resets."""
import torch

from . import APPROACH
from .course import HIGH, FRONT_SUPPORT_HOLD_S, ClimbPhase, WheelTransfer, wall_contact
from .model import HISTORY
from .robot import (DECIMATION, DT, EFFORT, FRONT_AXLE, HALF_TRACK, HOME, LEG_SCALE, LOWER,
                    MAX_SPEED, RADIUS, TREAD, UPPER, WHEEL_SCALE)

CONTROL_DT = DECIMATION * DT
CONTACTS = 7


def ticks(seconds):
    return round(seconds / CONTROL_DT)


def progress(edge, bottom, depth, loaded, usable):
    """Partial ascent progress requires support. Record the best value before masking rewards."""
    scale = depth.clamp_min(.01)[:, None]
    above = (bottom / scale).clamp(0., 1.)
    near = ((edge + 3*RADIUS) / (2*RADIUS)).clamp(0., 1.)
    forward = ((edge + RADIUS) / (1.5*RADIUS)).clamp(0., 1.)
    partial = .2 * above * (near + forward)
    landed = (edge > .4*RADIUS) & ((bottom - scale).abs() < .4*RADIUS) & loaded
    pairs = landed.reshape(-1, 2, 2)
    support = pairs.float().mean(dim=-1)
    landing = .6 * support + .2 * pairs.all(dim=-1)
    front = landing[:, 0] + partial[:, :2].mean(1) * loaded[:, 2:].float().mean(1)
    rear = landing[:, 1] + partial[:, 2:].mean(1)
    return torch.stack((front, rear * support[:, 0]), dim=1) * usable[:, None]


def mirror(device):
    # Angular velocity is an axial vector. Gravity and velocity are polar vectors.
    perm = torch.tensor([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8, 13, 12, 15, 14], device=device)
    signs = torch.tensor([-1., 1., 1.] * 4 + [1.] * 4, device=device)
    fi = torch.cat((torch.arange(9, device=device), perm+9, perm+25, perm+41))
    fs = torch.cat((signs.new_tensor([-1., 1., -1., 1., -1., 1., 1., -1., -1.]), signs.repeat(3)))
    return fi, fs, perm, signs


class Task:
    """Fixed task slots keep teacher and student sampling balanced across resets."""
    def __init__(self, physics, num_envs, device, max_height, course=None):
        self.physics = physics
        self.device = device
        self.collision_size = CONTACTS
        self.reflection = mirror(device)
        self.leg_scale, self.wheel_scale = LEG_SCALE, WHEEL_SCALE
        self.wheel_gain = torch.full((4,), 1. / (RADIUS * WHEEL_SCALE), device=device)
        self.axle_y = torch.tensor([HALF_TRACK, -HALF_TRACK] * 2, device=device)
        self.ids = torch.arange(num_envs, device=device)
        self.teacher = self.ids.remainder(2).bool()
        slot = (self.ids // 2) % 8
        self.flat = (slot == 0) | (slot == 4) | (slot == 7)
        self.down = slot == 3
        self.stairs = self.down & ((self.ids // 16) % 2 == 1)
        self.random_height = (slot == 2) | (slot == 5)
        self.compound = slot == 5
        self.front_only = slot == 6
        self.phase = ClimbPhase(self.flat, self.down, CONTROL_DT)
        self.weight = torch.full((num_envs,), float(physics.weight), device=device)
        self.transfer = WheelTransfer(self.phase, CONTROL_DT, self.weight)
        self.course = self.transfer.curriculum
        self.heights = torch.linspace(.03, max_height, 16, device=device)
        self.level = torch.zeros_like(self.ids)
        self.level[self.front_only] = 7
        self.down_streak = torch.zeros_like(self.ids)
        if course is not None:
            self.level.copy_(course["level"])
            self.down_streak.copy_(course["down_streak"])
            self.course.restore(course["ascent"])
        self.home = self.weight.new_tensor(HOME)
        self.scale = self.weight.new_tensor(LEG_SCALE + (WHEEL_SCALE,) * 4)
        self.low = self.weight.new_tensor(LOWER[:12] + tuple(-v for v in MAX_SPEED[12:]))
        self.high = self.weight.new_tensor(UPPER[:12] + MAX_SPEED[12:])
        self.effort = self.weight.new_tensor(EFFORT)
        self.depth = torch.zeros_like(self.weight)
        self.speed = torch.zeros_like(self.depth)
        self.drive = self.weight.new_zeros(num_envs, 3)
        self.next_drive = torch.zeros_like(self.drive)
        self.actions = self.weight.new_zeros(num_envs, 16)
        self.wheel_zero = self.weight.new_zeros(num_envs, 4)
        self.best = self.weight.new_zeros(num_envs, 2)
        self.tick = torch.zeros_like(self.ids)
        self.held = torch.zeros_like(self.tick)
        self.rolled = torch.zeros_like(self.tick)
        self.gap = torch.zeros_like(self.tick)
        self.recent = torch.zeros_like(self.tick)
        self.unsafe = torch.zeros_like(self.flat)
        self.passed_front = torch.zeros_like(self.flat)
        self.before_stop = torch.zeros_like(self.flat)
        self.peak = torch.zeros_like(self.weight)
        self.horizon = torch.where(self.compound, ticks(14.), ticks(7.))
        self._reset(self.ids)
        self._observe(None)

    def curriculum_state(self):
        return dict(level=self.level.cpu(), down_streak=self.down_streak.cpu(), ascent=self.course.state())

    def _reset(self, ids):
        n = len(ids)
        u = torch.rand(n, 6, device=self.device)
        h = self.heights[self.level[ids]]
        random_h = self.heights[torch.randint(len(self.heights), (n,), device=self.device)]
        h = torch.where(self.random_height[ids], random_h, h)
        drop = (.025 + .01 * self.level[ids]).clamp_max(.15)
        h = torch.where(self.down[ids], -drop, h)
        self.depth[ids] = torch.where(self.flat[ids], 0., h)
        self.speed[ids] = .45 + .35*u[:, 0]
        self.drive[ids] = 0.
        self.drive[ids, 0] = self.speed[ids]
        # Empty ground includes reverse, pure yaw, arcs, switches and stops.
        mode = (u[:, 1]*8).long()
        flat = self.flat[ids]
        self.drive[ids, 0] = torch.where(flat & (mode < 3), 0., self.drive[ids, 0])
        self.drive[ids, 0] *= torch.where(flat & (mode == 3), -.65, 1.)
        yaw = torch.where(u[:, 2] < .5, -1., 1.) * (.08 + .55*u[:, 3])
        turn = (mode == 1) | (mode == 2) | (mode == 4)
        self.drive[ids, 2] = yaw * (flat & turn)
        self.next_drive[ids] = self.drive[ids]
        self.next_drive[ids, 0] *= torch.where(flat & (mode == 5), -.65, 1.)
        self.next_drive[ids, 0] *= ~(flat & (mode == 6))
        distance = .75 + .7*u[:, 4] + .25*self.compound[ids]
        self.physics.reset(ids, self.depth[ids], distance, .5 + .6*u[:, 5], self.stairs[ids])
        # Independent encoder origins prevent a fixed wheel angle from marking the approach.
        self.wheel_zero[ids] = 2 * torch.pi * torch.rand(n, 4, device=self.device)
        self.actions[ids] = self.best[ids] = self.peak[ids] = 0.
        self.tick[ids] = self.held[ids] = self.rolled[ids] = self.recent[ids] = self.gap[ids] = 0
        self.unsafe[ids] = self.passed_front[ids] = self.before_stop[ids] = False
        self.phase.reset(ids)
        self.transfer.reset(ids, self.depth[ids])

    def _commands(self):
        t = self.tick
        cmd = torch.where((t < ticks(3.5))[:, None], self.drive, self.next_drive)
        # The compound trajectory contains a command prefix, an uninterrupted climb and braking.
        vx = .4*((t < ticks(1.)).float() - ((t >= ticks(1.)) & (t < ticks(2.))).float())
        yaw = .3*(((t >= ticks(2.)) & (t < ticks(3.))).float()
                  - ((t >= ticks(3.)) & (t < ticks(4.))).float())
        vx += self.speed * ((t - ticks(4.5)) / ticks(.5)).clamp(0., 1.) * (t < ticks(12.))
        prefix = torch.stack((vx, torch.zeros_like(vx), yaw), dim=1)
        return torch.where(self.compound[:, None], prefix, cmd)

    def _observe(self, done):
        s = self.physics.state()
        self.command = self._commands()
        q = s["q"]
        phase = (q[:, 12:] + self.wheel_zero + torch.pi).remainder(2*torch.pi) - torch.pi
        frame = torch.cat((.25*s["omega"], s["gravity"], self.command, q[:, :12] - self.home[:12],
                           phase, .05*s["dq"], self.actions), dim=1)
        if done is None:
            self.history = frame[:, None].repeat(1, HISTORY, 1)
        else:
            shifted = torch.cat((self.history[:, 1:], frame[:, None]), dim=1)
            self.history = torch.where(done[:, None, None], frame[:, None], shifted)
        # Everything below is training-only. The student gets the history above.
        load = s["force"][..., 2].amax(dim=1)
        contacts = torch.cat((load, s["leg_force"].amax(1, keepdim=True),
                              s["pair_force"].amax(1, keepdim=True), s["base_force"].amax(1, keepdim=True)), 1)
        x = s["wheel"][..., 0]
        steps = (x >= 0.).float() + self.stairs[:, None]*((x >= TREAD).float() + (x >= 2*TREAD).float())
        clearance = s["wheel"][..., 2] - RADIUS - steps*self.depth[:, None]
        offset = s["pos"][:, :1] + torch.linspace(-.4, 1., 12, device=self.device)
        scan = (offset >= 0.).float() + self.stairs[:, None]*((offset >= TREAD).float() + (offset >= 2*TREAD).float())
        self.privileged = torch.cat((s["velocity"], (contacts > 8.).float(), clearance,
                                     load/self.weight[:, None], scan*self.depth[:, None],
                                     self.depth[:, None], x.clamp(-1., 1.), s["torque"]/self.effort), 1)

    def labels(self):
        return dict(stage=self.phase.stage, valid=self.phase.supervised, owner=self.phase.drive,
                    onset=self.transfer.onset, contact=self.recent > 0, start=self.tick == 0,
                    teacher=self.teacher, flat=self.flat)

    def _advance(self, ids, failed):
        up = self.phase.ascent[ids] & ~self.random_height[ids]
        front = self.front_only[ids]
        passed = torch.where(front, self.passed_front[ids], self.rolled[ids] >= ticks(.24))
        level = self.course.update(ids, up, front, passed, self.transfer.struck[ids],
                                   self.unsafe[ids], self.transfer.eligible[ids], self.level[ids],
                                   torch.zeros_like(ids), len(self.heights)-1)
        down = self.down[ids]
        prior = self.down_streak[ids]
        passed = (self.rolled[ids] >= ticks(.3)) & ~self.unsafe[ids]
        promote = down & passed & ((prior == 1) | (prior == -2))
        demote = down & ~passed & ((prior < 0) | failed[ids])
        next_streak = torch.where(passed, 1, torch.where(prior == 1, -2, -1))
        self.down_streak[ids] = torch.where(down & ~(promote | demote), next_streak, 0)
        self.level[ids] = torch.where(down, (level + promote.long() - demote.long()).clamp(0, 12), level)

    def step(self, action):
        prev = self.actions
        t = ((self.tick+1) / ticks(.3)).clamp_max(1.)
        alpha = t.square()*(3.-2.*t)
        filtered = torch.lerp(prev, action.clamp(-5., 5.), .6)
        target = (self.home + alpha[:, None]*self.scale*filtered).clamp(self.low, self.high)
        self.actions = (target - self.home)/self.scale
        self.physics.step(target)
        self.tick += 1
        s = self.physics.state()
        wheel, force = s["wheel"], s["force"]
        edge = wheel[..., 0]
        bottom = wheel[..., 2] - RADIUS
        loaded = force[..., 2].amax(1) > 8.
        height = self.depth[:, None]
        clearance = bottom - height
        face = wall_contact(edge[:, :2], clearance[:, :2], RADIUS, RADIUS, force[:, :, :2, 0])
        face &= self.phase.ascent[:, None]
        protected = torch.maximum(s["leg_force"], s["pair_force"])
        peak = protected.amax(1)
        hit = peak > self.transfer.threshold
        pair = s["pair_force"].amax(1) > self.transfer.threshold
        base = s["base_force"].amax(1) > self.transfer.threshold
        body_up = -s["gravity"][:, 2]
        failed = base | (body_up < .30) | (s["pos"][:, 0].abs() > 10.) | (s["pos"][:, 1].abs() > 4.5)
        upright = body_up > .8
        land = (edge > .4*RADIUS) & (clearance.abs() < .4*RADIUS) & loaded & self.phase.ascent[:, None]
        front, rear = land[:, :2], land[:, 2:].all(1)
        support = front.any(1) | loaded[:, 2:].any(1)
        before = self.phase.ascent & ~self.passed_front
        self.gap = (self.gap+1) * (before & ~support & (self.tick > ticks(.30)))
        self.unsafe |= failed | pair | (before & rear) | (self.gap > ticks(.12))
        usable = ~self.unsafe & (body_up > .5)
        self.held = (self.held+1) * (front.all(1) & usable & ~hit)
        held = self.held >= ticks(FRONT_SUPPORT_HOLD_S)
        new_hold = held & ~self.passed_front
        self.passed_front |= held
        stable = upright & (s["omega"][:, :2].norm(dim=1) < 2.)
        landed = land.all(1) & stable
        self.phase.observe(edge, bottom, loaded, face, front, held, landed, stable, ~failed & ~hit)
        self.phase.supervised |= self.flat & stable & loaded.all(1) & ~hit
        first_hit = hit & ~self.transfer.struck
        self.transfer.observe(self.tick, face, force[:, :, :2, 0], s["leg_force"], hit, bottom, edge,
                              loaded, held, rear, usable & self.phase.ascent, s["pair_force"])
        tactile = face.any(1) | front.any(1) | hit
        self.recent = torch.where(tactile, HISTORY, (self.recent-1).clamp_min(0))
        v, w = s["velocity"], s["omega"]
        linear = torch.exp(-(v[:, :2]-self.command[:, :2]).square().sum(1)/.35**2)
        angular = torch.exp(-(w[:, 2]-self.command[:, 2]).square()/.55**2)
        tracking = linear + .35*angular
        reward, credit = self.transfer.ascent_credit(tracking, linear, self.command[:, 0].abs(), base, .25)
        credit &= ~self.unsafe
        ordered = self.transfer.rear | (self.course.restored & self.course.rear)
        deck = landed & credit & (~self.transfer.eligible | ordered)
        bottom_ground = height * (1. + 2.*self.stairs[:, None])
        last_edge = 2.*TREAD*self.stairs[:, None]
        down_ok = ((edge > last_edge) & loaded & ((bottom-bottom_ground).abs() < .4*RADIUS)).all(1)
        rolling = torch.where(self.down, down_ok & upright, deck) & (v[:, 0] > .4*self.speed)
        self.rolled = (self.rolled+1)*rolling
        release = self.compound & (self.tick == ticks(12.))
        self.before_stop |= release & (self.rolled >= ticks(.24))
        braking = self.compound & (self.tick > ticks(12.))
        reward += .5 * (deck | (self.down & rolling))

        measured = progress(edge, bottom, self.depth, loaded, usable & self.phase.ascent)
        gain = (measured-self.best).clamp_min(0.)
        self.best = torch.maximum(self.best, measured)
        reward += credit * (12.*gain[:, 0] + 18.*gain[:, 1]*self.transfer.rear_ready + 2.*new_hold)
        reward += 3.*(new_hold & ~self.transfer.struck & credit)
        # Completing the transfer after the stop command cannot earn a braking reward.
        timely = ~braking | (self.before_stop & deck)
        reward = torch.where(timely, reward + self.transfer.reward, self.transfer.reward.clamp_max(0.))
        # Wheel lead and ground contact are trained before both flat and climbing maneuvers.
        approach = (self.phase.stage == APPROACH) & (self.command[:, 0] > .25) & (self.command[:, 2].abs() < .2)
        lead = edge[:, :2] + RADIUS - (s["pos"][:, :1] + FRONT_AXLE)
        deficit = ((.5*RADIUS-lead)/RADIUS).clamp(0., 1.5)
        reward -= .4*approach*(deficit.square() + .75*(~loaded[:, :2])).mean(1)
        reward -= self.flat * ((bottom[:, :2] - .04).clamp_min(0.)/RADIUS).mean(1)
        reward -= .35*(1.-body_up) + .005*(self.actions-prev).square().mean(1)
        excess = (peak-self.transfer.threshold).clamp_min(0.)/self.weight
        reward -= first_hit.float() + (excess-self.peak).clamp_min(0.) + pair.float() + 6.*failed
        self.peak = torch.maximum(self.peak, excess)
        motor = ((s["torque"].abs()/self.effort-.8).clamp_min(0.)).sum(1)
        signals = torch.stack((reward, motor, excess+base.float()), dim=1)
        done = failed | (self.tick >= self.horizon)
        ids = done.nonzero().flatten()
        if len(ids):
            self._advance(ids, failed)
            self._reset(ids)
        self._observe(done)
        return signals, done
