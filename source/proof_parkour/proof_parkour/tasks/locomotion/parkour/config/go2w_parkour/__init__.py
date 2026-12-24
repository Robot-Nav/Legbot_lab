"""Go2W training tasks for Proof-WF and Proof-MoE."""

from locolab.utils.gym_registration import register_manager_based_rl_env

WF_TEACHER = "Proof-WF-Heightmap-Parkour-PPO-Go2W"
WF_GRU = "Proof-WF-Vision-Parkour-GRU-Distill-Go2W"
WF_RSSM = "Proof-WF-Vision-Parkour-RSSM-Distill-Go2W"
MOE_TEACHER = "Proof-MoE-Heightmap-Parkour-PPO-Go2W"
MOE_GRU = "Proof-MoE-Vision-Parkour-GRU-Distill-Go2W"
MOE_RSSM = "Proof-MoE-Vision-Parkour-RSSM-Distill-Go2W"

TRAINING_TASKS = {
    WF_TEACHER: ("env_cfg", "ProofHeightmapParkourGo2WEnvCfg", "agents", "Go2WTeacherRunnerCfg"),
    WF_GRU: ("env_cfg", "ProofVisionParkourGo2WEnvCfg", "agents", "Go2WGruRunnerCfg"),
    WF_RSSM: ("env_cfg", "ProofVisionParkourGo2WEnvCfg", "agents", "Go2WRssmRunnerCfg"),
    MOE_TEACHER: ("moe_env", "MoEHeightmapEnvCfg", "moe_agents", "MoETeacherRunnerCfg"),
    MOE_GRU: ("moe_env", "MoEVisionEnvCfg", "moe_agents", "MoEGruRunnerCfg"),
    MOE_RSSM: ("moe_env", "MoEVisionEnvCfg", "moe_agents", "MoERssmRunnerCfg"),
}

for task_id, (env_module, env_name, agent_module, runner) in TRAINING_TASKS.items():
    register_manager_based_rl_env(
        task_id=task_id,
        env_cfg_module=f"{__name__}.{env_module}",
        env_cfg_name=env_name,
        agent_cfg_entry_points={"z_rl_cfg_entry_point": f"{__name__}.{agent_module}:{runner}"},
    )
