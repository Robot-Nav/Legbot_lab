"""Go2W simulation configuration for the external Unitree ROS description."""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from locolab.assets.robots.common import LocoLabArticulationCfg, assetx_export_usd_cfg
from locolab.utils.symmetry import complete_symmetry_mapping

LEGS = ("FR", "FL", "RR", "RL")
LEG_JOINTS = [f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf")]
WHEELS = [f"{leg}_foot_joint" for leg in LEGS]
WHEEL_RADIUS = 0.086  # Effective radius in metres for Unitree's Go2W wheel mesh.


def load_description():
    """Validate the action layout before invoking the USD converter."""
    path = Path(os.environ.get("GO2W_URDF", "")).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            "Set GO2W_URDF to unitree_ros/robots/go2w_description/urdf/go2w_description.urdf. "
            "Keep the adjacent dae directory in place."
        )
    robot = ET.parse(path).getroot()
    joints = {j.get("name"): j for j in robot.findall("joint") if j.get("type") != "fixed"}
    if set(joints) != set(LEG_JOINTS + WHEELS) or robot.find("./link[@name='base']") is None:
        raise ValueError("Expected the Unitree Go2W base, twelve leg joints and four driven wheels.")
    for name, joint in joints.items():
        axis = tuple(float(x) for x in joint.find("axis").get("xyz").split())
        expected = (1, 0, 0) if name.endswith("_hip_joint") else (0, 1, 0)
        if axis != expected or joint.find("child").get("link") != name.removesuffix("_joint"):
            raise ValueError(f"Unexpected axis or child link for {name}. Check the Unitree ROS revision.")
    return str(path.resolve()), {name: joint.find("limit").attrib for name, joint in joints.items()}


_URDF, _LIMITS = load_description()
WHEEL_SPEED = min(float(_LIMITS[name]["velocity"]) for name in WHEELS)


def drive(joints, stiffness, damping):
    """Use limits from the external description and simulation-only PD gains."""
    return ImplicitActuatorCfg(
        joint_names_expr=joints,
        joint_effort_limit={name: float(_LIMITS[name]["effort"]) for name in joints},
        joint_velocity_limit={name: float(_LIMITS[name]["velocity"]) for name in joints},
        stiffness=stiffness,
        damping=damping,
    )


# Reflection across the sagittal plane reverses hip abduction only.
_PARTS = ("hip", "thigh", "calf", "foot")
_JOINT_MIRROR = complete_symmetry_mapping(
    {
        f"{end}R_{part}_joint": (-1.0 if part == "hip" else 1.0, f"{end}L_{part}_joint")
        for end in "FR"
        for part in _PARTS
    }
)
_BODY_MIRROR = complete_symmetry_mapping({f"{end}R_{part}": f"{end}L_{part}" for end in "FR" for part in _PARTS})
_BODY_MIRROR["base"] = "base"

GO2W_CFG = LocoLabArticulationCfg(
    spawn=assetx_export_usd_cfg(
        asset_path=_URDF,
        foot_expression="/.*_foot/collisions.*",
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.42),
        joint_pos={
            ".*R_hip_joint": -0.1,
            ".*L_hip_joint": 0.1,
            "F[LR]_thigh_joint": 0.8,
            "R[LR]_thigh_joint": 1.0,
            ".*_calf_joint": -1.5,
            ".*_foot_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": drive(LEG_JOINTS, stiffness=25.0, damping=0.5),
        "wheels": drive(WHEELS, stiffness=0.0, damping=0.5),
    },
    joint_symmetry_mapping=_JOINT_MIRROR,
    spatial_symmetry_mapping=_BODY_MIRROR,
    joint_sdk_names=LEG_JOINTS + WHEELS,
)
