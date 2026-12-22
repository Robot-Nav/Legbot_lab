# SPDX-License-Identifier: Apache-2.0
"""Parallel PhysX simulator for the public Go2W example.

Launch Kit before importing Isaac Lab's scene, asset and sensor modules.
The simulator owns dynamics only. Policy inputs, rewards and resets are
assembled by the shared training task.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

from .robot import DECIMATION, DT, EFFORT, HOME, JOINTS, KD, KP, KW, OFFSET, START_Z, TREAD, urdf_text


def launch(device):
    from isaaclab.app import AppLauncher

    return AppLauncher(headless=True, device=str(device)).app


def _scene_config(num_envs, asset_path):
    import isaaclab.sim as sim
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab.utils import configclass

    def drives(names, kp, kd):
        limits = {name: EFFORT[JOINTS.index(name)] for name in names}
        return ImplicitActuatorCfg(joint_names_expr=list(names), stiffness=kp, damping=kd,
                                  effort_limit_sim=limits)

    # A unit friction multiplier on the terrain leaves the robot's sampled
    # contact coefficient unchanged on both sides of the edge.
    def block(length, movable):
        return sim.CuboidCfg(
            size=(length, 10., 2.),
            rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True) if movable else None,
            collision_props=sim.CollisionPropertiesCfg(contact_offset=.002, rest_offset=0.),
            physics_material=sim.RigidBodyMaterialCfg(static_friction=1., dynamic_friction=1.,
                                                        friction_combine_mode="multiply"),
        )

    def platform(name, start, end):
        return RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/" + name, spawn=block(end - start, True),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(.5 * (start + end), 0., -1.)),
        )

    root = "{ENV_REGEX_NS}/Robot"
    drive_cfg = sim.UrdfConverterCfg.JointDriveCfg

    @configclass
    class SceneConfig(InteractiveSceneCfg):
        approach = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Approach", spawn=block(12., False),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(-6., 0., -1.)),
        )
        first = platform("First", 0., TREAD)
        second = platform("Second", TREAD, 2 * TREAD)
        deck = platform("Deck", 2 * TREAD, 12.)
        robot = ArticulationCfg(
            prim_path=root,
            spawn=sim.UrdfFileCfg(
                asset_path=str(asset_path), usd_dir=str(asset_path.parent),
                fix_base=False, merge_fixed_joints=True, replace_cylinders_with_capsules=False,
                self_collision=True, activate_contact_sensors=True,
                joint_drive=drive_cfg(gains=drive_cfg.PDGainsCfg(stiffness=0., damping=0.)),
                rigid_props=sim.RigidBodyPropertiesCfg(linear_damping=0., angular_damping=0.),
                articulation_props=sim.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(-1., 0., START_Z), joint_pos=dict(zip(JOINTS, HOME, strict=True)),
            ),
            actuators={"legs": drives(JOINTS[:12], KP, KD), "wheels": drives(JOINTS[12:], 0., KW)},
        )
        contacts = ContactSensorCfg(prim_path=root + "/.*", history_length=DECIMATION)
        left = ContactSensorCfg(prim_path=root + "/FL_foot", history_length=DECIMATION,
                                filter_prim_paths_expr=[root + "/RL_foot"])
        right = ContactSensorCfg(prim_path=root + "/FR_foot", history_length=DECIMATION,
                                 filter_prim_paths_expr=[root + "/RR_foot"])

    return SceneConfig(num_envs=num_envs, env_spacing=26.)


class Physics:
    def __init__(self, num_envs, device):
        import torch
        from isaaclab.scene import InteractiveScene
        from isaacsim.core.utils.extensions import enable_extension
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab.utils.math import quat_apply

        enable_extension("isaacsim.asset.importer.urdf")
        self.sim = SimulationContext(SimulationCfg(dt=DT, device=str(device), render_interval=DECIMATION))
        self.cache = TemporaryDirectory(prefix="cats_scene_")
        asset = Path(self.cache.name) / "go2w.urdf"
        asset.write_text(urdf_text(), encoding="utf-8")
        self.scene = InteractiveScene(_scene_config(num_envs, asset))
        self.sim.reset()
        # Consume PhysX's initial kinematic targets before assigning per-scene
        # terrain heights. Subsequent resets never advance a running scene.
        self.sim.step(render=False)
        self.scene.update(DT)
        self.robot = self.scene["robot"]
        self.contacts = self.scene["contacts"]
        self.weight = float(self.robot.data.default_mass[0].sum()) * 9.81
        self.joints = self.robot.find_joints(list(JOINTS), preserve_order=True)[0]
        wheels = [joint.removesuffix("_joint") for joint in JOINTS[12:]]
        self.wheels = self.robot.find_bodies(wheels, preserve_order=True)[0]
        self.wheel_sensors = self.contacts.find_bodies(wheels, preserve_order=True)[0]
        self.leg_sensors = self.contacts.find_bodies(".*_(hip|thigh|calf)")[0]
        self.base_sensors = self.contacts.find_bodies("(base|Head_.*)")[0]
        self.quat_apply = quat_apply
        self.offsets = torch.zeros(num_envs, 4, 3, device=device)
        self.offsets[..., 1] = self.offsets.new_tensor([OFFSET, -OFFSET, OFFSET, -OFFSET])
        self.fresh = torch.ones(num_envs, device=device, dtype=torch.bool)

    def reset(self, ids, heights, distances, friction, stairs):
        origins = self.scene.env_origins[ids]
        # Single platforms have flush tops. A stair command repeats the
        # signed change in elevation once at each consecutive tread.
        for i, name in enumerate(("first", "second", "deck")):
            deck = self.scene[name]
            pose = deck.data.default_root_state[ids, :7].clone()
            pose[:, :3] += origins
            pose[:, 2] += heights * (1 + i * stairs)
            deck.write_root_pose_to_sim(pose, env_ids=ids)

        robot = self.robot
        root = robot.data.default_root_state[ids].clone()
        root[:, 0] = -distances
        root[:, :3] += origins
        robot.write_root_state_to_sim(root, env_ids=ids)
        robot.write_joint_state_to_sim(robot.data.default_joint_pos[ids], robot.data.default_joint_vel[ids], env_ids=ids)
        # The PhysX material tensor interface accepts CPU indices only.
        cpu_ids = ids.cpu()
        material = robot.root_physx_view.get_material_properties()
        material[cpu_ids, :, :2] = friction.cpu()[:, None, None]
        robot.root_physx_view.set_material_properties(material, cpu_ids)
        self.scene.reset(ids)
        self.fresh[ids] = True

    def step(self, targets):
        self.robot.set_joint_position_target(targets[:, :12], joint_ids=self.joints[:12])
        self.robot.set_joint_velocity_target(targets[:, 12:], joint_ids=self.joints[12:])
        for _ in range(DECIMATION):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(DT)
        self.fresh.zero_()

    def state(self):
        import torch

        data = self.robot.data
        origins = self.scene.env_origins
        wheel = data.body_link_pos_w[:, self.wheels] - origins[:, None]
        wheel += self.quat_apply(data.body_link_quat_w[:, self.wheels], self.offsets)
        # Reading sensors immediately after a partial reset can fetch the
        # previous physics tick. Exclude that tick until the next action.
        force = self.contacts.data.net_forces_w_history.masked_fill(self.fresh[:, None, None, None], 0.)
        pairs = [self.scene[k].data.force_matrix_w_history.norm(dim=-1).amax(dim=(2, 3))
                 for k in ("left", "right")]
        return dict(
            pos=data.root_link_pos_w - origins, gravity=data.projected_gravity_b,
            velocity=data.root_link_lin_vel_b, omega=data.root_link_ang_vel_b,
            q=data.joint_pos[:, self.joints], dq=data.joint_vel[:, self.joints],
            torque=data.applied_torque[:, self.joints].masked_fill(self.fresh[:, None], 0.),
            wheel=wheel, force=force[:, :, self.wheel_sensors],
            leg_force=force[:, :, self.leg_sensors].norm(dim=-1).amax(dim=-1),
            base_force=force[:, :, self.base_sensors].norm(dim=-1).amax(dim=-1),
            pair_force=torch.maximum(*pairs).masked_fill(self.fresh[:, None], 0.),
        )

    def close(self):
        del self.robot, self.contacts, self.scene
        self.sim.clear_all_callbacks()
        self.sim.clear_instance()
        self.cache.cleanup()
