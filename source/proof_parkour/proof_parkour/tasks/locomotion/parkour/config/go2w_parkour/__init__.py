"""Proof++ training environments for Unitree Go2W."""

from locolab.utils.gym_registration import register_manager_based_rl_env

for task, env, runner in (
    ("Heightmap-Parkour-PPO", "Heightmap", "Go2WTeacherRunnerCfg"),
    ("Vision-Parkour-GRU-Distill", "Vision", "Go2WGruRunnerCfg"),
    ("Vision-Parkour-RSSM-Distill", "Vision", "Go2WRssmRunnerCfg"),
):
    register_manager_based_rl_env(
        task_id=f"ProofPlusPlus-{task}-Go2W",
        env_cfg_module=f"{__name__}.env_cfg",
        env_cfg_name=f"Proof{env}ParkourGo2WEnvCfg",
        agent_cfg_entry_points={"z_rl_cfg_entry_point": f"{__name__}.agents:{runner}"},
    )
