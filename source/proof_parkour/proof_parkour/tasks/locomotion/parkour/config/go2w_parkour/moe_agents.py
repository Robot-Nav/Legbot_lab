"""Proof-MoE runners. Only the critic and retention loss consume terrain labels."""

from dataclasses import fields

from isaaclab.utils import configclass
from proof_rl.rl_cfg import ProofGateDistillationAlgorithmCfg

from .agents import (
    Go2WGruRunnerCfg,
    Go2WRssmRunnerCfg,
    Go2WTeacherRunnerCfg,
    VisionPPOCfg,
    WheeledPPOCfg,
    configure_vision_ppo,
)


@configclass
class MoEPPOCfg(WheeledPPOCfg):
    class_name: str = "proof_rl.algorithms.latent_moe:MoEPPO"
    balance_loss_coef: float = 1e-4
    retention_loss_coef: float = 0.1
    pretrain_terrain: bool = False


@configclass
class MoEDistillationCfg(ProofGateDistillationAlgorithmCfg):
    class_name: str = "proof_rl.algorithms.latent_moe:MoEDistillation"
    balance_loss_coef: float = 1e-4


@configclass
class MoEVisionPPOCfg(VisionPPOCfg):
    class_name: str = "proof_rl.algorithms.latent_moe:MoEVisionPPO"
    balance_loss_coef: float = 1e-4


def _inherit(base, cls):
    """Keep the same PPO and distillation settings as the baseline, including nested configs."""
    source = base.copy()
    return cls(**{f.name: getattr(source, f.name) for f in fields(source) if f.init and f.name != "class_name"})


_teacher = Go2WTeacherRunnerCfg()
_gru = Go2WGruRunnerCfg()


@configclass
class MoETeacherRunnerCfg(Go2WTeacherRunnerCfg):
    experiment_name = "proof_moe_go2w_heightmap"
    obs_groups = {
        "actor": list(_teacher.obs_groups["actor"]),
        "critic": ["priv", "heightmap", "terrain_group"],
    }
    actor = _teacher.actor.replace(class_name="proof_rl.models.latent_moe:MoETeacher")
    critic = _teacher.critic.replace(class_name="proof_rl.models.terrain_critic:TerrainCritic")
    algorithm = _inherit(_teacher.algorithm, MoEPPOCfg)


@configclass
class MoEGruRunnerCfg(Go2WGruRunnerCfg):
    experiment_name = "proof_moe_go2w_vision_gru"
    student = _gru.student.replace(class_name="proof_rl.models.latent_moe:MoEStudent")
    teacher = _gru.teacher.replace(class_name="proof_rl.models.latent_moe:MoETeacher")
    algorithm = _inherit(_gru.algorithm, MoEDistillationCfg)


@configclass
class MoERssmRunnerCfg(MoEGruRunnerCfg):
    """Use the RSSM posterior mean with the same teacher, routing loss and action head."""

    experiment_name = "proof_moe_go2w_vision_rssm"
    student = Go2WRssmRunnerCfg().student.replace(class_name="proof_rl.models.latent_moe:MoERssmStudent")


def configure_moe_vision_ppo(agent):
    """Restore the same four value heads as the parkour teacher."""
    configure_vision_ppo(agent)
    teacher = MoETeacherRunnerCfg()
    agent.obs_groups["critic"] = list(teacher.obs_groups["critic"])
    agent.algorithm = _inherit(agent.algorithm, MoEVisionPPOCfg)
    agent.algorithm.critic_cfg = teacher.critic.copy()
