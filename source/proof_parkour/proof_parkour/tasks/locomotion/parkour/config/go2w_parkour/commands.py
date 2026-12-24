"""Terrain-conditioned velocity commands and progression between difficulty levels."""

import math

import torch
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass
from locolab.tasks.manager_based.locomotion.velocity import mdp
from locolab.utils.terrains.terrain_utils import get_terrain_mask

FORWARD_TERRAINS = [
    "gap",
    "climb",
    "hurdle",
    "stairs_inv_high_straight",
    "stairs_30_straight",
    "stairs_30_inv_straight",
]


@configclass
class ParkourCommandsCfg:
    """Use low lateral speeds for fixed wheel axes and face down the lane on obstacles."""

    base_velocity = mdp.UniformVelocityCommandByTerrainCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 6.0),
        rel_heading_envs=1.0,
        rel_only_lin_vel_x_envs=0.45,
        zero_velocity_threshold=0.2,
        heading_command=True,
        heading_control_stiffness=0.8,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 1.1),
            lin_vel_y=(-0.12, 0.12),
            ang_vel_z=(-1.2, 1.2),
            heading=(-math.pi, math.pi),
        ),
        terrain_groups={
            "only_forward_terrains": {
                "terrain_names": FORWARD_TERRAINS,
                "ranges": {
                    "lin_vel_x": (0.7, 1.1),
                    "lin_vel_y": (0.0, 0.0),
                    "ang_vel_z": (-0.3, 0.3),
                    "heading": (-0.05, 0.05),
                },
            },
        },
    )


def course_progress(delta, forward, failed, target, half_tile):
    """Passing a straight lane requires forward progress and staying within the obstacle width."""
    progress = torch.where(forward, delta[:, 0], delta.norm(dim=1))
    off_course = forward & (delta[:, 1].abs() > 1.4)
    up = (progress > half_tile) & ~off_course & ~failed
    down = ~up & (off_course | failed | (progress < target))
    return up, down


def go2w_terrain_levels(env, env_ids):
    """Measure signed progress on straight lanes and distance on open terrain."""
    if env.common_step_counter == 0:
        return env.scene.terrain.terrain_levels.float().mean()
    terrain = env.scene.terrain
    if getattr(terrain, "env_terrain_indices", None) is None or not env.cfg.commands.base_velocity.terrain_groups:
        return mdp.terrain_levels(env, env_ids, log_by_terrain_type=False)
    forward = get_terrain_mask(env, FORWARD_TERRAINS)[env_ids]
    delta = env.scene["robot"].data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2]
    command = env.command_manager.get_command("base_velocity")[env_ids, :2]
    target = command.norm(dim=1) * env.max_episode_length_s * 0.5
    half_tile = terrain.cfg.terrain_generator.size[0] / 2
    up, down = course_progress(delta, forward, env.reset_terminated[env_ids], target, half_tile)
    terrain.update_env_origins(env_ids, up, down)
    return terrain.terrain_levels.float().mean()


@configclass
class ParkourCurriculumsCfg:
    """Log the mean level even when a small batch lacks some terrain types."""

    terrain_levels = CurrTerm(func=go2w_terrain_levels)
