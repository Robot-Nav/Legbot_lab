# SPDX-License-Identifier: Apache-2.0
"""Isaac Lab flat-ground scene, motor interface and observations for self-righting."""

import torch
from tensordict import TensorDict

import isaaclab.sim as sim
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import (
    EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg

from .robot import DECIMATION, DT, EFFORT, HOME, JOINTS, KD, KP, KW, MAX_SPEED, START_Z, spawner
from . import task

# The actuator interface groups legs and wheels. The policy uses [hip, thigh, calf, wheel] per limb.
MOTOR_ORDER = [j for i in range(4) for j in (3 * i, 3 * i + 1, 3 * i + 2, 12 + i)]
LEG_COLUMNS = [j for j in range(16) if j % 4 != 3]
WHEEL_COLUMNS = [3, 7, 11, 15]
MOTORS = [JOINTS[j] for j in MOTOR_ORDER]
WHEEL_LINKS = [j.removesuffix("_joint") for j in JOINTS[12:]]
POSITION_SCALE = 0.25
WHEEL_SCALE = 8.0


def spawn_ground(prim_path, cfg, translation=None, orientation=None):
    """Create a local PhysX plane without a remote USD dependency."""
    from pxr import UsdGeom, UsdPhysics

    plane = UsdGeom.Plane.Define(sim.get_current_stage(), prim_path)
    plane.CreateAxisAttr("Z")
    plane.CreateWidthAttr(cfg.size[0])
    plane.CreateLengthAttr(cfg.size[1])
    prim = plane.GetPrim()
    sim.standardize_xform_ops(prim, translation=translation, orientation=orientation)
    UsdPhysics.CollisionAPI.Apply(prim)
    material_path = prim_path + "/material"
    cfg.physics_material.func(material_path, cfg.physics_material)
    sim.bind_physics_material(prim_path, material_path)
    return prim


def robot_cfg():
    def drives(names, kp, kd):
        return ImplicitActuatorCfg(
            joint_names_expr=list(names), stiffness=kp, damping=kd,
            effort_limit_sim={j: EFFORT[JOINTS.index(j)] for j in names},
            velocity_limit_sim={j: MAX_SPEED[JOINTS.index(j)] for j in names},
        )

    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=spawner(),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., START_Z), joint_pos=dict(zip(JOINTS, HOME))),
        actuators={"legs": drives(JOINTS[:12], KP, KD), "wheels": drives(JOINTS[12:], 0., KW)},
    )


def motor_entity():
    return SceneEntityCfg("robot", joint_names=MOTORS, preserve_order=True)


def relative_angles(env, asset_cfg):
    q = mdp.joint_pos_rel(env, asset_cfg)
    q[:, 3::4] = 0.
    return q


def last_action(env):
    return env.action_manager.action[:, MOTOR_ORDER]


def accelerations(env, asset_cfg):
    return env.scene["robot"].data.joint_acc[:, asset_cfg.joint_ids]


def contact_history(env, sensor_cfg):
    force = env.scene["contact_forces"].data.net_forces_w_history[:, :, sensor_cfg.body_ids]
    loads = force.norm(dim=-1)
    return torch.cat((loads.amax(dim=1, keepdim=True), loads), dim=1).flatten(1)


def term(func, scale=1., noise=0., **params):
    return ObservationTermCfg(
        func=func, params=params, clip=(-100., 100.), scale=scale,
        noise=AdditiveUniformNoiseCfg(n_min=-noise, n_max=noise) if noise else None,
    )


@configclass
class Actions:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=list(JOINTS[:12]), scale=POSITION_SCALE,
        use_default_offset=True, preserve_order=True,
    )
    wheel_vel = mdp.JointVelocityActionCfg(
        asset_name="robot", joint_names=list(JOINTS[12:]), scale=WHEEL_SCALE,
        use_default_offset=False, preserve_order=True,
        clip={j: (-v, v) for j, v in zip(JOINTS[12:], MAX_SPEED[12:])},
    )


@configclass
class Policy(ObservationGroupCfg):
    omega = term(mdp.base_ang_vel, .25, .2)
    gravity = term(mdp.projected_gravity, 1., .05)
    command = term(task.zero_command)
    angles = term(relative_angles, 1., .03, asset_cfg=motor_entity())
    speeds = term(mdp.joint_vel_rel, .05, 2., asset_cfg=motor_entity())
    action = term(last_action)

    def __post_init__(self):
        self.history_length = 4
        self.enable_corruption = True
        self.flatten_history_dim = True
        self.concatenate_terms = True


@configclass
class Critic(ObservationGroupCfg):
    velocity = term(mdp.base_lin_vel, 2.)
    omega = term(mdp.base_ang_vel, .25)
    gravity = term(mdp.projected_gravity)
    command = term(task.zero_command)
    angles = term(relative_angles, asset_cfg=motor_entity())
    speeds = term(mdp.joint_vel_rel, .05, asset_cfg=motor_entity())
    action = term(last_action)
    acceleration = term(accelerations, 1.e-4, asset_cfg=motor_entity())
    torque = term(mdp.joint_effort, .01, asset_cfg=motor_entity())
    contacts = term(contact_history, .001, sensor_cfg=SceneEntityCfg(
        "contact_forces", body_names=WHEEL_LINKS, preserve_order=True,
    ))
    height = ObservationTermCfg(func=task.base_height, clip=(-1., 1.), scale=2.5)


def make_cfg(num_envs, device, seed):
    material = sim.RigidBodyMaterialCfg(
        static_friction=1., dynamic_friction=1., friction_combine_mode="average", restitution_combine_mode="average",
    )

    @configclass
    class Scene(InteractiveSceneCfg):
        terrain = AssetBaseCfg(
            prim_path="/World/ground", collision_group=-1,
            spawn=sim.GroundPlaneCfg(func=spawn_ground, usd_path="", size=(400., 400.), physics_material=material),
        )
        robot = robot_cfg()
        contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, update_period=DT)

    cfg = ManagerBasedRLEnvCfg(
        seed=seed, decimation=DECIMATION, episode_length_s=6.,
        sim=sim.SimulationCfg(device=device, dt=DT, render_interval=DECIMATION, physics_material=material),
        scene=Scene(num_envs=num_envs, env_spacing=4.),
        observations={"policy": Policy(), "critic": Critic()},
        actions=Actions(),
        rewards={
            "right_and_stand": RewardTermCfg(func=task.self_righting_score, weight=1.),
            "effort": RewardTermCfg(func=task.effort_cost, weight=-.05),
            "rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-.002),
            "joint_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-2., params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINTS[:12])),
            }),
        },
        terminations={"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
        events={
            "mass": EventTermCfg(func=mdp.randomize_rigid_body_mass, mode="startup", params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "mass_distribution_params": (.9, 1.1), "operation": "scale", "recompute_inertia": True,
            }),
            "com": EventTermCfg(func=mdp.randomize_rigid_body_com, mode="startup", params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "com_range": {axis: (-.02, .02) for axis in "xyz"},
            }),
            "friction": EventTermCfg(func=mdp.randomize_rigid_body_material, mode="startup", params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                "static_friction_range": (0., 2.), "dynamic_friction_range": (0., 2.),
                "restitution_range": (0., .5), "num_buckets": 64, "make_consistent": True,
            }),
            "joints": EventTermCfg(func=mdp.reset_joints_by_scale, mode="reset", params={
                "position_range": (.75, 1.25), "velocity_range": (0., 0.),
            }),
            "gains": EventTermCfg(func=mdp.randomize_actuator_gains, mode="reset", params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (.9, 1.1), "damping_distribution_params": (.9, 1.1),
                "operation": "scale",
            }),
            "fall": EventTermCfg(func=task.reset_fallen, mode="reset"),
        },
    )
    if device.startswith("cuda") and num_envs <= 64:
        # Small debugging scenes need fewer contact and broad-phase buffers.
        cfg.sim.physx.gpu_max_rigid_contact_count = 2**18
        cfg.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2**20
        cfg.sim.physx.gpu_found_lost_pairs_capacity = 2**18
        cfg.sim.physx.gpu_total_aggregate_pairs_capacity = 2**18
    elif device.startswith("cuda") and num_envs >= 1024:
        cfg.sim.physx.gpu_max_rigid_patch_count = 2**20
        cfg.sim.physx.gpu_collision_stack_size = 2**29
    return cfg


class SelfRightingEnv(ManagerBasedRLEnv):
    def load_managers(self):
        super().load_managers()
        robot = self.scene["robot"]
        sensor = self.scene["contact_forces"]
        self.legs = robot.find_joints(list(JOINTS[:12]), preserve_order=True)[0]
        self.wheel_joints = robot.find_joints(list(JOINTS[12:]), preserve_order=True)[0]
        self.wheels = sensor.find_bodies(WHEEL_LINKS, preserve_order=True)[0]
        self.base = sensor.find_bodies("base")[0][0]
        self.leg_limits = robot.data.joint_pos_limits[:, self.legs]
        self.leg_effort = torch.tensor(EFFORT[:12], device=self.device)
        self.wheel_speed = torch.tensor(MAX_SPEED[12:], device=self.device)
        self.leg_step = torch.tensor(MAX_SPEED[:12], device=self.device) * self.step_dt
        self.weight = robot.data.default_mass.sum(dim=1).to(self.device) * 9.81
        self.contact_threshold = self.weight[:, None] * .05
        self.settle_steps = round(.8 / self.step_dt)
        self.age = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.zero_offset = torch.zeros(self.num_envs, 12, device=self.device)

    def step(self, action):
        data = self.scene["robot"].data
        active = (self.age >= self.settle_steps)[:, None]
        current = data.joint_pos[:, self.legs]
        neutral = data.default_joint_pos[:, self.legs]
        request = neutral + POSITION_SCALE * action[:, LEG_COLUMNS] + self.zero_offset
        target = request.clamp(current - self.leg_step, current + self.leg_step)
        target = target.clamp(self.leg_limits[..., 0], self.leg_limits[..., 1])
        legs = (torch.where(active, target, current) - neutral) / POSITION_SCALE
        wheels = torch.where(active, action[:, WHEEL_COLUMNS], 0.)
        self.age += 1
        return super().step(torch.cat((legs, wheels), dim=-1))

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self.age[env_ids] = 0
        self.zero_offset[env_ids] = torch.empty_like(self.zero_offset[env_ids]).uniform_(-.035, .035)


class TrainingBatch:
    """Adapt Isaac Lab's vectorized API and reuse the latest noisy frame for the actor."""

    def __init__(self, env):
        self.unwrapped = env
        self.num_envs = env.num_envs
        self.device = env.device
        self.num_actions = env.action_manager.total_action_dim

    def get_observations(self):
        obs = self.unwrapped.obs_buf
        history = obs["policy"]
        frames = []
        start = 0
        for index, width in enumerate((3, 3, 3, 16, 16, 16)):
            block = history[:, start:start + 4 * width].reshape(self.num_envs, 4, width)
            if index == 3:
                block[:, :, 3::4] = 0.  # Mask wheel angles after observation noise.
            frames.append(block[:, -1])
            start += 4 * width
        return TensorDict(
            {"policy": history, "single_obs": torch.cat(frames, dim=1), "critic": obs["critic"]},
            batch_size=[self.num_envs], device=self.device,
        )

    def reset(self):
        _, extra = self.unwrapped.reset()
        return self.get_observations(), extra

    def step(self, actions):
        _, reward, terminated, timeout, extra = self.unwrapped.step(actions.clamp(-10., 10.))
        extra["time_outs"] = timeout
        return self.get_observations(), reward, terminated | timeout, extra
