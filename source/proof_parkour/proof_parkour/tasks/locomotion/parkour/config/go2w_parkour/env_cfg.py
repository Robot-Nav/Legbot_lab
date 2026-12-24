"""Go2W teacher and depth student environments."""

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass
from locolab.utils.physics import set_locomotion_physics, set_self_collisions

from proof_parkour.assets.go2w import LEGS
from proof_parkour.utils.terrains.terrains_cfg import ROUGH_TERRAINS_CFG

from .actions import Go2WActionsCfg
from .commands import ParkourCommandsCfg, ParkourCurriculumsCfg
from .events import ExterioMaskEventCfg, VisionEventCfg
from .observations import (
    DepthCorruptionMaskObsCfg,
    ExterioMaskObsCfg,
    HeightmapObsCfg,
    PrivObsCfg,
    PropObsCfg,
    VisionObsCfg,
)
from .rewards import Go2WRewardsCfg, Go2WTrackingCfg
from .scene import Go2WSceneCfg, Go2WVisionSceneCfg
from .terminations import ParkourTerminationsCfg

TRAIN_NUM_ENVS = 4096


@configclass
class Go2WObservationsCfg:
    prop: PropObsCfg = PropObsCfg()
    priv: PrivObsCfg = PrivObsCfg()
    heightmap: HeightmapObsCfg = HeightmapObsCfg()


@configclass
class Go2WTeacherObsCfg(Go2WObservationsCfg):
    exterio_mask: ExterioMaskObsCfg = ExterioMaskObsCfg()


@configclass
class Go2WVisionObsCfg(Go2WObservationsCfg):
    # Evaluate image history before looking up the mask for the sampled frames.
    depth_image: VisionObsCfg = VisionObsCfg()
    depth_corrupt: DepthCorruptionMaskObsCfg = DepthCorruptionMaskObsCfg()


@configclass
class Go2WParkourEnvCfg(ManagerBasedRLEnvCfg):
    actions: Go2WActionsCfg = Go2WActionsCfg()
    commands: ParkourCommandsCfg = ParkourCommandsCfg()
    terminations: ParkourTerminationsCfg = ParkourTerminationsCfg()
    curriculum: ParkourCurriculumsCfg = ParkourCurriculumsCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        set_locomotion_physics(
            self.sim,
            physx={"rigid_patch_count": 10 * 2**15},
            mjwarp={"cone": "elliptic", "impratio": 5.0, "njmax": 128, "nconmax": 24},
            steel={"margin": 0.002, "articulation_constraint_max": 192, "update_mass_matrix_interval": 2},
        )
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        for leg in LEGS:
            getattr(self.scene, f"{leg}_foot_height_scanner").update_period = self.decimation * self.sim.dt
        set_self_collisions(self.scene.robot.spawn, True)
        self.scene.terrain.max_init_terrain_level = 0

    def use_pretrain_terrain(self, enabled: bool):
        if enabled:
            self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG.copy()
            self.scene.terrain.virtual_obstacles = {}
            self.commands.base_velocity.terrain_groups = {}
            self.scene.feet_volume_points = None
            self.events.register_virtual_obstacles = None
            if isinstance(self.rewards, Go2WRewardsCfg):
                self.rewards.stuck = None
                self.rewards.course_drift = None
                self.rewards.obstacle_progress = None
                self.rewards.cheat = None
                self.rewards.volume_points_penetration = None

    def apply_play_overrides(self):
        self.scene.num_envs = 10
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.virtual_obstacles["edges"].debug_vis = True


@configclass
class ProofHeightmapParkourGo2WEnvCfg(Go2WParkourEnvCfg):
    scene: Go2WSceneCfg = Go2WSceneCfg(num_envs=TRAIN_NUM_ENVS, env_spacing=2.5)
    observations: Go2WTeacherObsCfg = Go2WTeacherObsCfg()
    events: ExterioMaskEventCfg = ExterioMaskEventCfg()
    rewards: Go2WRewardsCfg = Go2WRewardsCfg()


@configclass
class ProofVisionParkourGo2WEnvCfg(Go2WParkourEnvCfg):
    scene: Go2WVisionSceneCfg = Go2WVisionSceneCfg(num_envs=TRAIN_NUM_ENVS, env_spacing=2.5)
    observations: Go2WVisionObsCfg = Go2WVisionObsCfg()
    events: VisionEventCfg = VisionEventCfg()
    rewards: Go2WTrackingCfg = Go2WTrackingCfg()

    def __post_init__(self):
        super().__post_init__()
        # Sample the 50 ms camera period on 5 ms physics ticks. Reading
        # lazily on 20 ms policy ticks rounds the sample period up to 60 ms.
        self.scene.lazy_sensor_update = False
        self.events.register_virtual_obstacles = None

    def enable_vision_ppo(self):
        """Restore the reward sensors and terms that pure distillation skips."""
        self.scene.feet_volume_points = Go2WSceneCfg().feet_volume_points
        self.events.register_virtual_obstacles = VisionEventCfg().register_virtual_obstacles
        self.rewards = Go2WRewardsCfg()


@configclass
class ProofHeightmapParkourGo2WEnvCfg_PLAY(ProofHeightmapParkourGo2WEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.apply_play_overrides()
        self.scene.height_scanner.debug_vis = True
        if self.scene.feet_volume_points is not None:
            self.scene.feet_volume_points.debug_vis = True


@configclass
class ProofVisionParkourGo2WEnvCfg_PLAY(ProofVisionParkourGo2WEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.apply_play_overrides()
        self.scene.depth_camera.debug_vis = True
