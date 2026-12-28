# SPDX-License-Identifier: Apache-2.0
"""Flat-ground self-righting rewards and reset distribution for the example robot."""
import math

import torch

from .robot import START_Z
from . import ROLLOUT_STEPS


def zero_command(env):
    # Keep the deployed observation contract, with no drive request during recovery.
    return env.scene["robot"].data.root_pos_w.new_zeros((env.num_envs, 3))


def base_height(env):
    return env.scene["robot"].data.root_pos_w[:, 2:3] - env.scene.env_origins[:, 2:3]


def fall_angles(count, device, iteration):
    """Both sides, back and end-over-end falls, with random world yaw."""
    u = torch.rand(count, 5, device=device)
    back_fraction = 0.15 + 0.30 * min(1., iteration / 2000.)
    back = u[:, 0] < back_fraction
    end = u[:, 0] > .9
    sign = torch.where(u[:, 1] < .5, -1., 1.)
    roll = sign * torch.where(back, 150. + 30.*u[:, 2], 80. + 40.*u[:, 2])
    roll = torch.where(end, 40.*u[:, 2] - 20., roll)
    pitch = torch.where(end, sign * (80. + 40.*u[:, 3]), 40.*u[:, 3] - 20.)
    return torch.deg2rad(roll), torch.deg2rad(pitch), (2.*u[:, 4]-1.) * math.pi


def reset_fallen(env, env_ids):
    from isaaclab.utils.math import quat_from_euler_xyz

    robot = env.scene["robot"]
    state = robot.data.default_root_state[env_ids].clone()
    state[:, :3] = env.scene.env_origins[env_ids]
    state[:, 2] += 1.6 * START_Z
    angles = fall_angles(len(env_ids), env.device, env.common_step_counter // ROLLOUT_STEPS)
    state[:, 3:7] = quat_from_euler_xyz(*angles)
    state[:, 7:10].uniform_(-.15, .15)
    state[:, 10:13].uniform_(-.5, .5)
    robot.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
    robot.write_root_velocity_to_sim(state[:, 7:], env_ids=env_ids)


def self_righting_score(env):
    """Reward rotating upright first, then loading the wheels and settling at stand height."""
    data = env.scene["robot"].data
    up = -data.projected_gravity_b[:, 2].clamp(-1., 1.)
    leg_error = (data.joint_pos[:, env.legs] - data.default_joint_pos[:, env.legs]).square().mean(-1)
    force = env.scene["contact_forces"].data.net_forces_w
    count = (force[:, env.wheels, 2] > env.contact_threshold).sum(-1)
    linear_sq = data.root_link_lin_vel_w.square().sum(-1)
    angular_sq = data.root_link_ang_vel_w.square().sum(-1)
    height = base_height(env).squeeze(-1)
    orientation = 1. - up.acos() / math.pi
    stance = up.clamp_min(0.).square() * torch.exp(-((height - START_Z) / (0.25 * START_Z)).square())
    pose = torch.exp(-leg_error / .4**2)
    still = 1. / (1. + linear_sq / .45**2 + angular_sq / 1.2**2)
    support = count.float() / 4.
    score = 2. * orientation + stance * (1. + pose + support + 2. * pose * support * still)
    # A rolling robot can be upright and fully supported. Give a braking
    # gradient even far from rest, without penalizing the initial roll.
    score -= up.clamp_min(0.).square() * (.6 * torch.log1p(linear_sq / .65**2) + .2 * torch.log1p(angular_sq / 2.**2))

    # Allow the wheels to help roll the body over. As the robot settles,
    # reward a quiet four-wheel stance. Body speed alone misses spinning
    # wheels and repeated leg kicks. Use actual joint speeds in rad/s.
    settle = ((env.age - env.settle_steps) * (env.step_dt / 1.5)).clamp(0., 1.)
    wheels = data.joint_vel[:, env.wheel_joints].square().mean(-1)
    legs = data.joint_vel[:, env.legs].square().mean(-1)
    motion = torch.log1p(wheels / 8.**2) + .5 * torch.log1p(legs / 3.**2)
    score += settle * (stance * pose * still * (count == 4) - .6 * motion)

    return (env.age > env.settle_steps) * score


def effort_cost(env):
    """Allow a push against the floor, but discourage sustained saturation and hard impacts."""
    data = env.scene["robot"].data
    force = env.scene["contact_forces"].data.net_forces_w[:, env.base]
    impact = (force.norm(dim=-1) / (4. * env.weight) - 1.).clamp_min(0.)
    legs = data.applied_torque[:, env.legs] / env.leg_effort
    wheels = data.joint_vel[:, env.wheel_joints] / env.wheel_speed
    return (env.age > env.settle_steps) * (legs.square().sum(-1) + wheels.square().mean(-1) + impact)
