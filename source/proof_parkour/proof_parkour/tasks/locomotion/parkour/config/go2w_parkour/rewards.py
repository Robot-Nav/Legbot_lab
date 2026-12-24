"""Velocity tracking, rolling contact and obstacle traversal for Go2W."""

import torch
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from locolab.tasks.manager_based.locomotion.velocity import mdp
from locolab.utils.terrains.terrain_utils import get_terrain_mask

from proof_parkour.assets.go2w import LEG_JOINTS, WHEEL_RADIUS, WHEELS
from proof_parkour.tasks.locomotion.parkour.mdp import cheat

from .commands import FORWARD_TERRAINS
from .observations import WHEEL_LINKS, wheel_load


def rolling_weight(under, ahead):
    """Relax rolling constraints as relief grows ahead of or under the wheels."""
    low, high = under.amin(dim=1), under.amax(dim=1)
    relief = torch.maximum(high, ahead.amax(dim=1)) - torch.minimum(low, ahead.amin(dim=1))
    approach = ((relief / WHEEL_RADIUS - 1.0) / 2.0).clamp(0.0, 1.0)
    crossing = (((high - low) / WHEEL_RADIUS - 1.0) / 2.0).clamp(0.0, 1.0)
    return ((1.0 - 0.6 * approach) * (1.0 - crossing)).nan_to_num(nan=0.0)


def _rolling(env):
    """Share one scan reduction across all rewards on this policy step."""
    if getattr(env, "_rolling_step", None) != env.common_step_counter:
        sensors = env.scene.sensors
        under = torch.cat(
            [sensors[f"{name}_height_scanner"].data.ray_hits_w.torch[..., 2] for name in WHEEL_LINKS], dim=1
        )
        ahead = sensors["height_scanner"].data.ray_hits_w.torch[..., 2]
        env._rolling_weight = rolling_weight(under, ahead)
        env._rolling_step = env.common_step_counter
    return env._rolling_weight


def track_rolling_velocity(env, command_name, std):
    """Give the robot more latitude to accelerate into a step."""
    command = env.command_manager.get_command(command_name)
    error = env.scene["robot"].data.root_lin_vel_b.torch[:, :2] - command[:, :2]
    x_std = std * (2.0 - _rolling(env))
    return torch.exp(-(error[:, 0] / x_std).square() - (error[:, 1] / std).square())


def obstacle_progress(env):
    """Reward signed horizontal progress in the commanded direction near obstacles."""
    robot = env.scene["robot"].data
    command = env.command_manager.get_command("base_velocity")[:, :2]
    direction = torch.nn.functional.normalize(command, dim=1)
    velocity = quat_apply_inverse(yaw_quat(robot.root_quat_w.torch), robot.root_lin_vel_w.torch)
    progress = (velocity[:, :2] * direction).sum(dim=1)
    return (1.0 - _rolling(env)) * progress.clamp(-1.5, 1.5)


def rolling_cost(linear, angular, load, rolling):
    """Approximate contact speed with v + omega cross (0, 0, -radius)."""
    dx = linear[..., 0] - WHEEL_RADIUS * angular[..., 1]
    dy = linear[..., 1] + WHEEL_RADIUS * angular[..., 0]
    slip = ((dx.square() + dy.square()) / 0.25).clamp_max(1.0)
    support = (3.0 * load).clamp(0.0, 1.0)
    # Account for unloaded wheels so lifting the wheels cannot erase the cost.
    contact = (support * slip + (1.0 - support)).mean(dim=1)
    front, rear = load[:, :2].sum(dim=1), load[:, 2:].sum(dim=1)
    bias = (front - rear).abs() / (front + rear).clamp_min(1.0)
    return rolling * contact + rolling.square() * bias.square()


def wheel_contact_cost(env, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg):
    robot = env.scene[asset_cfg.name].data
    return rolling_cost(
        robot.body_link_lin_vel_w.torch[:, asset_cfg.body_ids],
        robot.body_link_ang_vel_w.torch[:, asset_cfg.body_ids],
        wheel_load(env, sensor_cfg),
        _rolling(env),
    )


def wheel_impact_cost(env, sensor_cfg: SceneEntityCfg):
    """Penalize peak forces above the robot's weight on a single wheel."""
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    weight = env.scene["robot"].data.body_mass.torch.sum(dim=1, keepdim=True) * 9.81
    peak = forces.norm(dim=-1).amax(dim=1) / weight.clamp_min(1e-6)
    return (peak - 1.0).relu().square().clamp_max(4.0).mean(dim=1)


def wheel_stance_cost(env, asset_cfg: SceneEntityCfg):
    """Align left/right wheels in the heading frame on even terrain."""
    data = env.scene[asset_cfg.name].data
    offsets = data.body_link_pos_w.torch[:, asset_cfg.body_ids] - data.root_pos_w.torch[:, None, :]
    local = quat_apply_inverse(yaw_quat(data.root_quat_w.torch)[:, None, :], offsets)
    # Ordered pairs are FR/FL and RR/RL. Ignore lateral separation.
    split = (local[:, ::2] - local[:, 1::2]) / (2.0 * WHEEL_RADIUS)
    cost = (1.0 + split[..., 0].square() + split[..., 2].square()).sqrt() - 1.0
    return _rolling(env) * cost.mean(dim=1)


def motor_torque_cost(env):
    """Use per-joint simulated effort limits for both leg and wheel targets."""
    robot = env.scene["robot"]
    limit = robot.data.joint_effort_limits.torch.clamp_min(1e-6)
    demand = (robot.actuators.computed_effort.torch.abs() / limit).clamp_max(1.0)
    return (demand.square() + 50.0 * (demand - 0.8).relu().square()).sum(dim=1)


def course_drift(env):
    """Discourage steering around straight obstacles."""
    lateral = env.scene["robot"].data.root_pos_w.torch[:, 1] - env.scene.env_origins[:, 1]
    return get_terrain_mask(env, FORWARD_TERRAINS) * (lateral.abs() - 0.2).relu().clamp_max(1.5)


@configclass
class Go2WTrackingCfg:
    """Track commanded speeds during distillation without computing the teacher's costs."""

    track_lin_vel_xy_exp = RewTerm(
        func=track_rolling_velocity, weight=1.5, params={"command_name": "base_velocity", "std": 0.5}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.5}
    )


@configclass
class Go2WRewardsCfg(Go2WTrackingCfg):
    """Apply pose and position limits only to the legs. Wheel angles wrap continuously."""

    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    wheel_contact = RewTerm(
        func=wheel_contact_cost,
        weight=-0.3,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_LINKS, preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_LINKS, preserve_order=True),
        },
    )
    wheel_impact = RewTerm(
        func=wheel_impact_cost,
        weight=-0.25,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_LINKS, preserve_order=True)},
    )
    wheel_stance = RewTerm(
        func=wheel_stance_cost,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=WHEEL_LINKS, preserve_order=True)},
    )
    stand_still = RewTerm(
        func=mdp.stand_still,
        weight=-1.0,
        params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)},
    )
    joint_hip_deviation_l2 = RewTerm(
        func=mdp.joint_deviation_l2,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint")},
    )
    joint_deviation_l2 = RewTerm(
        func=mdp.joint_deviation_l2,
        weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)},
    )
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)},
    )
    joint_torques_l2_soft_limit = RewTerm(func=motor_torque_cost, weight=-0.1)
    joint_power_l1 = RewTerm(
        func=mdp.joint_power_l1,
        weight=-2.0e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS + WHEELS)},
    )
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    action_smoothness_l2 = RewTerm(func=mdp.action_smoothness_l2, weight=-0.01)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_(calf|thigh|hip)"),
            "threshold": 1.0,
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-0.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_LINKS)},
    )
    is_alive = RewTerm(func=mdp.is_alive, weight=0.1)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-100.0)
    course_drift = RewTerm(func=course_drift, weight=-0.5)
    obstacle_progress = RewTerm(func=obstacle_progress, weight=0.75)
    stuck = RewTerm(func=mdp.stuck_penalty, weight=-1.0, params={"command_name": "base_velocity"})
    cheat = RewTerm(func=cheat, weight=-1.0, params={"parkour_terrains": FORWARD_TERRAINS})
    volume_points_penetration = RewTerm(
        func=mdp.volume_points_penetration,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("feet_volume_points")},
    )
