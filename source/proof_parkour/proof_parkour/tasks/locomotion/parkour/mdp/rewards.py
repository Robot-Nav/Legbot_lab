from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from locolab.utils.terrains.terrain_utils import get_terrain_mask

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


def _get_cached_reward_terrain_mask(
    env: ManagerBasedRLEnv, terrain_names: Sequence[str], cache_name: str
) -> torch.Tensor:
    """Return a cached mask for envs on the requested terrain names."""
    terrain = getattr(env.scene, "terrain", None)
    cache_owner = terrain if terrain is not None else env
    cache_key = f"_cached_reward_{cache_name}_terrain_mask"
    if hasattr(cache_owner, cache_key):
        return getattr(cache_owner, cache_key)

    mask = get_terrain_mask(env, list(terrain_names))
    setattr(cache_owner, cache_key, mask)
    return mask


@torch.jit.script
def _cheat_penalty(quat_xyzw: torch.Tensor, is_parkour: torch.Tensor, tan_limit: float) -> torch.Tensor:
    """1 on parkour envs whose body +x yaw leaves the forward cone.

    ``tan_limit`` is ``tan(limit_angle)`` for ``limit_angle`` in ``(0, pi/2)``.
    In that range ``|atan2(fy, fx)| > limit`` is ``|fy| > fx * tan(limit)``,
    which also keeps ``atan2(0, 0) == 0`` from counting as a penalty.
    Body +x from a ``(x, y, z, w)`` quaternion is ``(1 - 2(y^2 + z^2), 2(xy + wz))``.
    """
    qx = quat_xyzw[:, 0]
    qy = quat_xyzw[:, 1]
    qz = quat_xyzw[:, 2]
    qw = quat_xyzw[:, 3]
    forward_x = 1.0 - 2.0 * (qy * qy + qz * qz)
    forward_y = 2.0 * (qx * qy + qw * qz)
    cheat = forward_y.abs() > forward_x * tan_limit
    return (cheat & is_parkour).float()


def cheat(
    env: ManagerBasedRLEnv,
    parkour_terrains: Sequence[str],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    limit_angle: float = 0.8,
) -> torch.Tensor:
    """Penalize yawing off the world +x axis on parkour terrain.

    The course is aligned with +x, so a large heading means the policy is
    turning away instead of facing the obstacle. ``limit_angle`` is in radians
    and must lie in ``(0, pi/2)``.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    is_parkour_terrain = _get_cached_reward_terrain_mask(env, parkour_terrains, "parkour_terrains")
    return _cheat_penalty(asset.data.root_quat_w.torch, is_parkour_terrain, math.tan(limit_angle))
