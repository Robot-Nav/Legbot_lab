# SPDX-License-Identifier: Apache-2.0
"""Training-only phase labels, graded curriculum and ordered wheel transfer."""
import torch

from .robot import DECIMATION, DT, RADIUS

APPROACH, FRONT, REAR, DECK, DOWN = range(5)
HIGH = 1.5 * RADIUS
FRONT_SUPPORT_HOLD_S = .12
GUIDE_S, GUIDE_M, ONSET_S = .20, RADIUS, .10

# Simulation shaping coefficients, scaled to the loaded model's weight.
STRIKE_WEIGHT, BRUSH_PEAK_WEIGHT, PEAK_WEIGHTS = .1, .55, 3.
BRUSH_DURATION_S, BRUSH_EXCESS_S = .02, .004
CONTACT_S, EXCESS_WEIGHT_S = .12, .04
FULL_POINTS, FRONT_POINTS = 8, 6
CONTACT_POINTS = dict(clean=4, brush=4, limited=2)


def wall_contact(x, clearance, radius_x, radius_z, force_x):
    """Match opposing force to the same tire at the wall or a low top corner."""
    # Above the lip, the wheel's horizontal reach at lip height is shorter
    # than its full radius. A rolling tire on the lower floor alone is no hit.
    above = (1. + clearance / radius_z).clamp(0., 1.)
    reach = radius_x * (1. - above.square()).sqrt()
    near = (x < 0.) & (clearance <= 0.) & ((x + reach).abs() <= .025)
    return near & (force_x.amin(dim=1) < -8.)


class ClimbPhase:
    """Label the next action using the last completed physics step."""

    def __init__(self, flat, down, dt):
        self.down = down
        self.ascent = ~(flat | down)
        self.stage = torch.zeros_like(flat, dtype=torch.long)
        self.drive = ~down
        self.supervised = torch.zeros_like(flat)
        self.return_steps = torch.zeros_like(self.stage)
        self.return_hold = max(1, round(FRONT_SUPPORT_HOLD_S / dt))

    def reset(self, ids):
        self.stage[ids] = torch.where(self.down[ids], DOWN, APPROACH)
        self.drive[ids] = ~self.down[ids]
        self.supervised[ids] = False
        self.return_steps[ids] = 0

    def observe(self, edge, bottom, loaded, face, front_contact, front_held, landed, stable, clean):
        """Do not label brief contact gaps as a switch back to driving."""
        front = front_contact.any(dim=1)
        hit = face.any(dim=1)
        split = front & (edge[:, 2:] < 0.).any(dim=1)
        floor = (stable & clean & loaded.all(dim=1) & (bottom.abs() <= .045).all(dim=1)
                 & (edge < -(RADIUS + .05)).all(dim=1))
        self.return_steps = (self.return_steps + 1) * floor

        # Either wheel can arrive first. A low curb may be crossed without
        # sampling a wall impulse, so deck support is also a valid first event.
        stage = self.stage
        first = (stage == APPROACH) & (hit | front)
        slipped = hit & ~front
        stage = torch.where(first | slipped, FRONT, stage)
        transfer = torch.where(stage == DECK, split, front_held)
        stage = torch.where(transfer, REAR, stage)
        stage = torch.where(landed & clean, DECK, stage)
        stage = torch.where(self.return_steps >= self.return_hold, APPROACH, stage)
        self.stage = torch.where(self.ascent, stage, self.stage)
        self.drive = (self.stage == APPROACH) | (self.stage == DECK)

        # During a bounce or just before touchdown the expert stays assigned,
        # but the router gets no target. Descents use their own motion curriculum.
        driving = ((self.stage == APPROACH) & floor) | ((self.stage == DECK) & landed & loaded.all(dim=1))
        climbing = ((self.stage == FRONT) | (self.stage == REAR)) & (hit | split)
        self.supervised = clean & (driving | climbing)


class AscentCurriculum:
    """Separate evidence of learning from the clean-success and impact counters."""

    def __init__(self, ids, dt, body_weight):
        self.weight = body_weight
        self.clear_ticks = round(FRONT_SUPPORT_HOLD_S / dt)
        self.points = torch.zeros_like(ids)
        self.missed = torch.zeros_like(ids, dtype=torch.bool)
        self.over_steps = torch.zeros_like(ids)
        self.excess_ns = torch.zeros_like(ids, dtype=torch.float32)
        self.not_brush = torch.zeros_like(self.missed)
        self.blocked = torch.zeros_like(self.missed)
        self.reloaded = torch.zeros_like(self.missed)
        self.wheel_first = torch.zeros_like(self.missed)
        self.clear = torch.zeros_like(ids)
        self.front = torch.zeros_like(self.missed)
        self.rear = torch.zeros_like(self.missed)
        self.rear_ticks = torch.zeros_like(ids)
        self.wall_overload = torch.zeros_like(self.missed)
        self.restored = torch.zeros_like(self.missed)

    def state(self):
        return {k: getattr(self, k).cpu() for k in ("points", "missed")}

    def restore(self, state):
        for k in ("points", "missed"):
            getattr(self, k).copy_(state[k])

    def reset(self, ids):
        # Only per-episode measurements are cleared here. Scores survive partial resets.
        self.over_steps[ids] = self.excess_ns[ids] = self.clear[ids] = 0
        self.not_brush[ids] = self.reloaded[ids] = False
        self.blocked[ids] = self.wheel_first[ids] = False
        self.front[ids] = self.rear[ids] = False
        self.rear_ticks[ids] = 0
        self.wall_overload[ids] = self.restored[ids] = False

    def wall_cost(self, face, force_x):
        """Opposing load on the harder-hit front tire, never vertical support or a leg strike."""
        wall = (-force_x[:, :DECIMATION] * face[:, None]).amax(dim=2).clamp_min(0.)
        ratio = wall / self.weight[:, None]
        overload = ratio.amax(dim=1) >= PEAK_WEIGHTS
        self.wall_overload |= overload
        # Mean over physics substeps. Normal tire contact is free.
        return (ratio - 1.).clamp(0., PEAK_WEIGHTS).mean(dim=1)

    def contact(self, forces, wheel_before, pair_hit, held, rear_deck, usable, high):
        # Each control tick contains four physics samples, newest first.
        # Keep the force and time budgets across discontinuous contacts.
        f = forces[:, :DECIMATION].flip(1)
        over = f > STRIKE_WEIGHT * self.weight[:, None]
        hit = over.any(1)
        self.wheel_first |= (self.over_steps == 0) & (wheel_before | (~high & held & ~hit))
        peak = f.amax(1)
        self.not_brush |= peak >= BRUSH_PEAK_WEIGHT * self.weight
        self.blocked |= pair_hit | (peak >= PEAK_WEIGHTS * self.weight)
        self.excess_ns += (f - STRIKE_WEIGHT * self.weight[:, None]).clamp_min(0.).sum(1) * DT
        self.over_steps += over.sum(1)
        self.not_brush |= (self.over_steps > round(BRUSH_DURATION_S / DT)) | (self.excess_ns > BRUSH_EXCESS_S * self.weight)
        self.blocked |= ((self.over_steps > round(CONTACT_S / DT))
                         | (self.excess_ns > EXCESS_WEIGHT_S * self.weight))
        self.clear = (self.clear + 1) * ~hit

        # Track actual order even after a collision, separately from clean bonuses.
        self.rear_ticks = (self.rear_ticks + 1) * (self.front & held & rear_deck & usable)
        self.rear |= self.rear_ticks >= self.clear_ticks
        self.front |= self.wheel_first & held & ~rear_deck & usable
        # An old hold cannot prove that the robot recovered after a later strike.
        self.reloaded = ~hit & (self.reloaded | (held & (self.clear >= self.clear_ticks)))
        # A past hold does not authorize a new reward after losing support.
        self.restored = ((self.over_steps > 0) & self.front & self.reloaded & held & usable
                         & ~self.blocked & ~self.wall_overload)

    def update(self, ids, tried, front_only, completed, struck, unsafe, high, level, floor, top):
        """Advance on repeatable results, hold isolated misses, retreat on unsafe or repeated failures."""
        # High platforms require actual front-before-rear support, even after a light scrape.
        ordered = torch.where(front_only, self.front[ids], self.rear[ids])
        valid = tried & completed & (~high | ordered) & ~unsafe
        clean = valid & ~struck
        controlled = valid & struck & self.wheel_first[ids] & ~self.blocked[ids] & self.reloaded[ids]
        clean &= ~self.wall_overload[ids]
        controlled &= ~self.wall_overload[ids]
        brush = controlled & ~self.not_brush[ids]
        limited = controlled & ~brush
        recovery = valid & ~(clean | controlled)
        miss = tried & ~valid
        retreat = tried & (unsafe | (miss & self.missed[ids]))
        earned = (clean.long() * CONTACT_POINTS["clean"] + brush.long() * CONTACT_POINTS["brush"]
                  + limited.long() * CONTACT_POINTS["limited"])
        target = torch.where(front_only, FRONT_POINTS, FULL_POINTS)
        points = self.points[ids] + earned
        advance = (earned > 0) & (points >= target)
        # A harsh recovery holds the level and breaks the current run of credits.
        self.points[ids] = torch.where(advance | retreat | recovery, 0, points)
        self.missed[ids] = torch.where(tried, miss & ~retreat, self.missed[ids])
        up = advance & (level < top)
        down = retreat & (level > floor)
        return level + up.long() - down.long()


def guide_weight(iteration, expert_steps):
    """Remove the transient lift reference by the end of expert practice."""
    return max(0., 1. - (iteration - 1) / max(1, expert_steps))


def first_contact(face, force_x, leg_force, threshold):
    """Contact history index 0 is newest. Compare the oldest qualifying substeps."""
    age = torch.arange(force_x.shape[1], device=force_x.device) + 1
    wheel = ((force_x < -8.) & face[:, None]).any(dim=-1)
    first_wheel = (age * wheel).amax(dim=1)
    first_leg = (age * (leg_force > threshold[:, None])).amax(dim=1)
    return first_wheel > first_leg


class WheelTransfer:
    """One contact sequence per ascent, with separate timers for the two front wheels."""

    def __init__(self, phase, dt, body_weight):
        self.phase, self.dt = phase, dt
        self.curriculum = AscentCurriculum(phase.stage, dt, body_weight)
        self.threshold = body_weight * STRIKE_WEIGHT
        self.guide = 1.
        self.eligible = torch.zeros_like(phase.ascent)
        self.onset = torch.zeros_like(self.eligible)
        self.touch = phase.stage.new_full((len(phase.stage), 2), -1)
        self.wheel_first = torch.zeros_like(self.eligible)
        self.struck = torch.zeros_like(self.eligible)
        self.front = torch.zeros_like(self.eligible)
        self.rear = torch.zeros_like(self.eligible)
        self.rear_early = torch.zeros_like(self.eligible)
        self.start_z = self.touch.new_zeros(self.touch.shape, dtype=torch.float32)
        self.best_rise = torch.zeros_like(self.start_z)

    def reset(self, ids, depth):
        self.curriculum.reset(ids)
        self.eligible[ids] = self.phase.ascent[ids] & (depth >= HIGH)
        self.touch[ids] = -1
        self.onset[ids] = False
        self.wheel_first[ids] = self.struck[ids] = False
        self.front[ids] = self.rear[ids] = self.rear_early[ids] = False
        self.best_rise[ids] = self.start_z[ids] = 0.

    def observe(self, tick, face, force_x, leg_force, hit, bottom, edge, loaded, held, rear_deck, usable,
                pair_history):
        # A wheel falling back down can learn recovery but cannot earn the same
        # first contact or the same centimeter of vertical travel a second time.
        active = self.eligible
        new = active[:, None] & face & (self.touch < 0)
        first = new.any(dim=1) & (self.touch < 0).all(dim=1)
        # Compare both protected contacts at physics resolution. Wheel-pair
        # loads still carry their own cost in the environment.
        protected = torch.maximum(leg_force, pair_history)
        before = first_contact(face, force_x, protected, self.threshold)
        pair = (pair_history > self.threshold[:, None]).any(1)
        wall_cost = self.curriculum.wall_cost(face, force_x)
        self.curriculum.contact(protected, before, pair, held, rear_deck, usable, active)
        wheel_first = first & before & ~self.struck
        strike = hit & ~self.struck & active
        self.wheel_first |= wheel_first
        self.struck |= hit
        self.touch = torch.where(new, tick[:, None], self.touch)
        self.start_z = torch.where(new, bottom[:, :2], self.start_z)
        age = tick[:, None] - self.touch
        clean = self.wheel_first & ~self.struck & usable
        self.rear_early |= active & rear_deck & ~self.front
        new_front = clean & held & ~self.front & ~self.rear_early & ~first
        new_rear = clean & self.front & rear_deck & ~self.rear
        new_rear &= held & self.curriculum.rear
        self.front |= new_front
        self.rear |= new_rear

        # Keep the onset target through brief bounces. A leg-first impact is
        # never a positive example, even if the tires subsequently hit the face.
        onset = ((self.touch >= 0) & (age < round(ONSET_S / self.dt))).any(dim=1)
        front = active & (self.phase.stage == FRONT)
        self.onset = front & clean & onset
        self.phase.supervised = torch.where(front, self.onset, self.phase.supervised)

        # CTBC-inspired short, per-side rising reference. Reward measured
        # increments only, with rear support and without injecting any actions.
        rear_support = (loaded[:, 2:] & (bottom[:, 2:].abs() < .045) & (edge[:, 2:] < 0.)).any(dim=1)
        guide_steps = round(GUIDE_S / self.dt)
        rising = (self.touch >= 0) & (age <= guide_steps) & (clean & rear_support & ~self.front)[:, None]
        u = (age / guide_steps).clamp(0., 1.)
        target = GUIDE_M * u.square() * (3. - 2. * u)
        rise = (bottom[:, :2] - self.start_z).clamp(0., GUIDE_M)
        gain = (rise - self.best_rise).clamp_min(0.) * rising
        self.best_rise += gain
        shortfall = ((target - rise).clamp_min(0.) / GUIDE_M).square() * rising
        lift = (gain / GUIDE_M - .25 * shortfall).mean(dim=1)
        # Penalize duration and magnitude even after an earlier, larger peak.
        # Normalize the simulated contact forces by body weight.
        load = ((leg_force - self.threshold[:, None]) / self.curriculum.weight[:, None]).clamp(0., 3.).mean(dim=1)
        wrong_first = strike & ~self.wheel_first
        transfer = self.guide * lift + 2. * new_front + 3. * new_rear
        self.reward = transfer - 2. * wrong_first - .5 * load * active
        # Keep the route to recovery open, but never pay clean bonuses for it.
        self.rear_ready = ~active | (self.front & held)
        self.rear_ready |= self.curriculum.restored
        # Keep the measured timing labels. Excessive tire pressure cannot
        # earn a clean lift or transfer bonus, even without a housing hit.
        self.reward -= transfer.clamp_min(0.) * self.curriculum.wall_overload + wall_cost

    def ascent_credit(self, tracking, linear, command_speed, base_collision, recovery_scale):
        """Keep measured tracking during impact. Resume on current front support."""
        # observe() latches both leg and same-side wheel strikes, including on
        # low steps. Neither landing nor braking clears a strike.
        clean = ~(self.phase.ascent & (self.struck | base_collision))
        recovery = recovery_scale * linear * (command_speed > 0.) * ~base_collision
        # Keep approach tracking. Do not pay the takeoff bonus for lifting
        # on a timer before any wheel reached a high platform.
        progress = clean & (~self.eligible | (self.wheel_first & ~self.rear_early))
        restored = self.phase.ascent & self.struck & self.curriculum.restored & ~base_collision
        full_tracking = (clean | restored) & ~self.curriculum.wall_overload
        progress = (progress | restored) & ~self.curriculum.wall_overload
        return torch.where(full_tracking, tracking, recovery), progress
