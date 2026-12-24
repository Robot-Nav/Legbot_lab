from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ManagerTermBase, ManagerTermBaseCfg, SceneEntityCfg
from locolab.utils.terrains.terrain_utils import get_terrain_mask

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def set_depth_corruption_terrain_mask(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    sensor_cfg: SceneEntityCfg,
    non_parkour_names: list[str],
) -> None:
    """Enable depth corruption only on the selected terrain types."""
    sensor = env.scene.sensors[sensor_cfg.name]
    enabled_mask = get_terrain_mask(env, non_parkour_names)

    for noise_cfg in sensor.noise_pipeline:
        noise_func = getattr(noise_cfg, "func", None)
        if not hasattr(noise_func, "set_enabled_env_mask"):
            continue
        if env_ids is None:
            noise_func.set_enabled_env_mask(enabled_mask)
        else:
            current_mask = noise_func.enabled_env_mask.clone()
            current_mask[env_ids] = enabled_mask[env_ids]
            noise_func.set_enabled_env_mask(current_mask)


class resample_exterio_latent_mask(ManagerTermBase):
    """Sample episode-level actor exteroceptive-latent dropout."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        probability = float(cfg.params.get("probability", 0.0))
        if not 0.0 < probability < 1.0:
            raise ValueError(f"`probability` must be in (0, 1), got {probability}.")

        self.probability = probability
        self.non_parkour_names: list[str] = cfg.params["non_parkour_names"]
        self.sensor_cfg: SceneEntityCfg = cfg.params.get("sensor_cfg", SceneEntityCfg("height_scanner"))
        env._exterio_latent_mask = torch.ones(env.num_envs, device=env.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        non_parkour_names: list[str],
        probability: float = 0.2,
        sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    ) -> None:
        del non_parkour_names, probability, sensor_cfg
        ids = _selected_env_ids(env, env_ids)
        eligible = get_terrain_mask(env, self.non_parkour_names)[ids]
        blind_mask = eligible & (torch.rand(len(ids), device=env.device) < self.probability)
        env._exterio_latent_mask[ids] = (~blind_mask).float()

        sensor = env.scene.sensors[self.sensor_cfg.name] if self.sensor_cfg.name in env.scene.sensors else None
        if sensor is not None and hasattr(sensor, "set_heightmap_blind_mask"):
            sensor.set_heightmap_blind_mask(env._exterio_latent_mask <= 0.0)


def _selected_env_ids(env: ManagerBasedEnv, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        ids = torch.arange(env.num_envs, device=env.device)
        return ids if env_ids is None else ids[env_ids]
    return torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
