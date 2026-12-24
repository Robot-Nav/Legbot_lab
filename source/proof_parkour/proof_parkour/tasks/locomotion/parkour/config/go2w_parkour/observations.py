"""Proprioception, privileged signals and synchronized vision observations."""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from locolab.tasks.manager_based.locomotion.velocity import mdp
from locolab.tasks.manager_based.locomotion.velocity.mdp import symmetry
from locolab.utils.symmetry import SymmetricObservationTermCfg as SymmObsTerm

import proof_parkour.tasks.locomotion.parkour.mdp as parkour_mdp
from proof_parkour.assets.go2w import LEG_JOINTS, LEGS, WHEELS

from .actions import mirror_last_action

WHEEL_LINKS = [f"{leg}_foot" for leg in LEGS]


def wheel_load(env, sensor_cfg: SceneEntityCfg):
    """Vertical force over one action interval, in units of static load per wheel."""
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history.torch
    vertical = forces[:, :, sensor_cfg.body_ids, 2].relu().mean(dim=1)
    weight = env.scene["robot"].data.body_mass.torch.sum(dim=1, keepdim=True) * 9.81
    return vertical * len(WHEEL_LINKS) / weight.clamp_min(1e-6)


def wheel_support(env, sensor_cfg: SceneEntityCfg):
    """Bound the force features so hard landings do not dominate the regression."""
    load = wheel_load(env, sensor_cfg)
    return load / (load + 0.5) - 0.5


@configclass
class PrivObsCfg(ObsGroup):
    """Velocity first, four support signals immediately before the wheel heights."""

    base_lin_vel = SymmObsTerm(
        func=mdp.base_lin_vel,
        clip=(-100.0, 100.0),
        symmetry_transform=symmetry.polar_vector,
    )

    base_ang_vel = SymmObsTerm(
        func=mdp.base_ang_vel,
        clip=(-100.0, 100.0),
        symmetry_transform=symmetry.axial_vector,
    )

    projected_gravity = SymmObsTerm(
        func=mdp.projected_gravity,
        symmetry_transform=symmetry.polar_vector,
    )

    velocity_commands = SymmObsTerm(
        func=mdp.generated_commands,
        params={"command_name": "base_velocity"},
        symmetry_transform=symmetry.velocity_command,
    )

    joint_pos = SymmObsTerm(
        func=mdp.joint_pos_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)},
        clip=(-100.0, 100.0),
        symmetry_transform=symmetry.joint_space,
    )

    joint_vel = SymmObsTerm(
        func=mdp.joint_vel_rel,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS + WHEELS, preserve_order=True)},
        clip=(-100.0, 100.0),
        symmetry_transform=symmetry.joint_space,
    )

    joint_effort = SymmObsTerm(
        func=mdp.joint_effort,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)},
        clip=(-100.0, 100.0),
        symmetry_transform=symmetry.joint_space,
    )

    joint_acc = SymmObsTerm(
        func=mdp.joint_acc,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)},
        clip=(-100.0, 100.0),
        symmetry_transform=symmetry.joint_space,
    )

    actions = SymmObsTerm(
        func=mdp.last_action,
        clip=(-10.0, 10.0),
        symmetry_transform=mirror_last_action,
    )

    wheel_support = SymmObsTerm(
        func=wheel_support,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=WHEEL_LINKS, preserve_order=True)},
        clip=(-1.0, 1.0),
        symmetry_transform=symmetry.body_scalar,
    )

    feet_height = SymmObsTerm(
        func=mdp.feet_height,
        params={"feet_names": WHEEL_LINKS},
        clip=(-10.0, 10.0),
        symmetry_transform=symmetry.named_body_scalar,
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class PropObsCfg(ObsGroup):
    """Ten samples per term. Wheel angles are unbounded and excluded."""

    base_ang_vel = SymmObsTerm(
        func=mdp.base_ang_vel,
        history_length=10,
        noise=Unoise(n_min=-0.2, n_max=0.2),
        clip=(-100.0, 100.0),
        symmetry_transform=symmetry.axial_vector,
    )
    projected_gravity = SymmObsTerm(
        func=mdp.projected_gravity,
        history_length=10,
        noise=Unoise(n_min=-0.05, n_max=0.05),
        symmetry_transform=symmetry.polar_vector,
    )
    velocity_commands = SymmObsTerm(
        func=mdp.generated_commands,
        history_length=10,
        params={"command_name": "base_velocity"},
        symmetry_transform=symmetry.velocity_command,
    )
    joint_pos = SymmObsTerm(
        func=mdp.joint_pos_rel,
        history_length=10,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)},
        noise=Unoise(n_min=-0.01, n_max=0.01),
        clip=(-100.0, 100.0),
        symmetry_transform=symmetry.joint_space,
    )
    joint_vel = SymmObsTerm(
        func=mdp.joint_vel_rel,
        history_length=10,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS + WHEELS, preserve_order=True)},
        noise=Unoise(n_min=-1.5, n_max=1.5),
        clip=(-100.0, 100.0),
        symmetry_transform=symmetry.joint_space,
    )
    actions = SymmObsTerm(
        func=mdp.last_action,
        history_length=10,
        clip=(-10.0, 10.0),
        symmetry_transform=mirror_last_action,
    )

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class VisionObsCfg(ObsGroup):
    depth_image = ObsTerm(  # (N, history, H, W), images[:, -1] shall be the latest frame.
        func=mdp.delayed_visualizable_image,
        params={
            "data_type": "distance_to_image_plane_noised_history",
            "sensor_cfg": SceneEntityCfg("depth_camera"),
            "history_skip_frames": 2,
            "num_output_frames": 2,
            "delayed_frame_ranges": (0, 1),  # 0 - 0.05s delay
        },
    )


@configclass
class HeightmapObsCfg(ObsGroup):
    height_scan = SymmObsTerm(
        func=mdp.height_scan,
        params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": 0.35},
        clip=(-10.0, 10.0),
        symmetry_transform=symmetry.height_scan_y,
    )

    def __post_init__(self):
        self.enable_corruption = False


@configclass
class ExterioMaskObsCfg(ObsGroup):
    exterio_mask = SymmObsTerm(
        func=parkour_mdp.exterio_latent_mask,
        symmetry_transform=symmetry.identity,
    )

    def __post_init__(self):
        self.enable_corruption = False


@configclass
class DepthCorruptionMaskObsCfg(ObsGroup):
    depth_corrupt = ObsTerm(
        func=parkour_mdp.depth_image_valid_mask,
        params={
            "data_type": "distance_to_image_plane_noised_depth_valid_mask_history",
            "reference_data_type": "distance_to_image_plane_noised_history",
            "sensor_cfg": SceneEntityCfg("depth_camera"),
            "height_sensor_cfg": SceneEntityCfg("height_scanner"),
        },
    )

    def __post_init__(self):
        self.enable_corruption = False
