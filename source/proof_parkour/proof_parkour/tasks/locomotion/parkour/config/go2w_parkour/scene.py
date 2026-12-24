"""Go2W parkour scenes with a heightmap teacher and an optional depth camera."""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.utils import configclass
from locolab.assets.sensors.noisy_camera import NoisyRayCasterCameraCfg
from locolab.assets.sensors.volume_points import (
    Grid3dPointsGeneratorCfg,
    VolumePointsCfg,
)
from locolab.utils.debug_viz.markers import PURPLE_RAY_CASTER_MARKER_CFG
from locolab.utils.scene import blue_sky_light_cfg, rough_terrain_visual_material_cfg
from locolab.utils.terrains import (
    GreedyconcatEdgeCylinderCfg,
    TerrainImporterCfg,
)

from proof_parkour.assets.go2w import GO2W_CFG, WHEEL_RADIUS
from proof_parkour.assets.sensors import (
    BLIND_HEIGHT_SCAN_RAY_CASTER_MARKER_CFG,
    BlindHeightmapRayCaster,
)
from proof_parkour.utils.terrains.terrains_cfg import PARKOUR_TERRAINS_CFG

from .camera import depth_camera_cfg

_TREAD = WHEEL_RADIUS / 2**0.5


def wheel_scanner(leg):
    return RayCasterCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{leg}_foot",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="world",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.03, size=[0.03, 0.03]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        visualizer_cfg=PURPLE_RAY_CASTER_MARKER_CFG,
    )


@configclass
class Go2WSceneCfg(InteractiveSceneCfg):
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=PARKOUR_TERRAINS_CFG.copy(),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=rough_terrain_visual_material_cfg(),
        debug_vis=False,
        virtual_obstacles={
            "edges": GreedyconcatEdgeCylinderCfg(
                cylinder_radius=0.05,
                min_points=2,
                terrain_names=[
                    "gap",
                    "climb",
                    "stairs_inv_high_straight",
                ],
                default_mesh_xyz_range=((-3.9, 3.9), (-3.9, 3.9), (-1.0, 1.0)),
                terrain_mesh_xyz_ranges={
                    "gap": ((-3.9, 3.9), (-2.0, 2.0), (-0.5, 0.5)),
                    "climb": ((-3.9, 3.9), (-3.9, 3.9), (0.1, 1.0)),
                    "stairs_inv_high_straight": ((-3.9, 3.9), (-1.5, 1.5), (-0.1, 2.5)),
                },
                max_edge_direction_z_ratio=0.2,
            ),
        },
    )

    robot: ArticulationCfg = GO2W_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    height_scanner: RayCasterCfg = RayCasterCfg(
        class_type=BlindHeightmapRayCaster,
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.6, 0.0, 5.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.7, 0.8]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        visualizer_cfg=BLIND_HEIGHT_SCAN_RAY_CASTER_MARKER_CFG,
    )
    FL_foot_height_scanner = wheel_scanner("FL")
    FR_foot_height_scanner = wheel_scanner("FR")
    RL_foot_height_scanner = wheel_scanner("RL")
    RR_foot_height_scanner = wheel_scanner("RR")
    contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/(base|.*_(foot|calf|hip|thigh))", history_length=4, track_air_time=True
    )

    # Probe the wheel envelope on both sides of the joint frame for virtual edges.
    feet_volume_points: VolumePointsCfg | None = VolumePointsCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_foot",
        points_generator=Grid3dPointsGeneratorCfg(
            x_min=-_TREAD,
            x_max=_TREAD,
            x_num=2,
            y_min=-0.05,
            y_max=0.05,
            y_num=2,
            z_min=-_TREAD,
            z_max=_TREAD,
            z_num=2,
        ),
        debug_vis=False,
    )
    sky_light: AssetBaseCfg = blue_sky_light_cfg()


@configclass
class Go2WVisionSceneCfg(Go2WSceneCfg):
    depth_camera: NoisyRayCasterCameraCfg = depth_camera_cfg()
    feet_volume_points: VolumePointsCfg | None = None
