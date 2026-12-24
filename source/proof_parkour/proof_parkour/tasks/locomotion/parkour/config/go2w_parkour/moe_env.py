"""Privileged terrain labels for Proof-MoE value estimation and skill retention."""

import torch
from isaaclab.managers import ManagerTermBase, ObservationGroupCfg
from isaaclab.utils import configclass
from locolab.tasks.manager_based.locomotion.velocity.mdp import symmetry
from locolab.utils.symmetry import SymmetricObservationTermCfg

from .env_cfg import (
    Go2WTeacherObsCfg,
    Go2WVisionObsCfg,
    ProofHeightmapParkourGo2WEnvCfg,
    ProofHeightmapParkourGo2WEnvCfg_PLAY,
    ProofVisionParkourGo2WEnvCfg,
    ProofVisionParkourGo2WEnvCfg_PLAY,
)

# Groups 0 and 1 are exactly the warm-up terrains. IDs stay fixed across curricula.
TERRAIN_GROUPS = (
    ("slope", "slope_inv"),
    ("stairs_30", "stairs_30_inv", "discrete"),
    ("stairs_30_straight", "stairs_30_inv_straight", "stairs_inv_high_straight", "hurdle", "climb"),
    ("gap",),
)


class terrain_group(ManagerTermBase):
    """Map the simulator's current sub-terrain indices to the four value heads."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        terrain = env.scene.terrain
        if terrain.env_terrain_indices is None or terrain.cfg.terrain_generator is None:
            raise ValueError("Proof-MoE requires a terrain generator with per-environment sub-terrain IDs.")
        groups = {name: idx for idx, names in enumerate(TERRAIN_GROUPS) for name in names}
        names = terrain.cfg.terrain_generator.sub_terrains
        unknown = set(names) - groups.keys()
        if unknown:
            raise ValueError(f"Assign a critic group to each new terrain: {sorted(unknown)}")
        self.lookup = torch.tensor([groups[name] for name in names], dtype=torch.float32, device=env.device)

    def __call__(self, env):
        return self.lookup[env.scene.terrain.env_terrain_indices].view(-1, 1)


@configclass
class TerrainGroupObsCfg(ObservationGroupCfg):
    group = SymmetricObservationTermCfg(func=terrain_group, symmetry_transform=symmetry.identity)
    enable_corruption = False


@configclass
class MoETeacherObsCfg(Go2WTeacherObsCfg):
    terrain_group: TerrainGroupObsCfg = TerrainGroupObsCfg()


@configclass
class MoEVisionObsCfg(Go2WVisionObsCfg):
    terrain_group: TerrainGroupObsCfg = TerrainGroupObsCfg()


@configclass
class MoEHeightmapEnvCfg(ProofHeightmapParkourGo2WEnvCfg):
    observations: MoETeacherObsCfg = MoETeacherObsCfg()


@configclass
class MoEVisionEnvCfg(ProofVisionParkourGo2WEnvCfg):
    observations: MoEVisionObsCfg = MoEVisionObsCfg()


@configclass
class MoEHeightmapEnvCfg_PLAY(ProofHeightmapParkourGo2WEnvCfg_PLAY):
    observations: MoETeacherObsCfg = MoETeacherObsCfg()


@configclass
class MoEVisionEnvCfg_PLAY(ProofVisionParkourGo2WEnvCfg_PLAY):
    observations: MoEVisionObsCfg = MoEVisionObsCfg()
