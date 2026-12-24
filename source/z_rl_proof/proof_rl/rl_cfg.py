from __future__ import annotations

from dataclasses import MISSING

from isaaclab.utils import configclass
from z_rl.adaptor.isaaclab.distillation_cfg import ZRlDistillationAlgorithmCfg
from z_rl.adaptor.isaaclab.rl_cfg import ZRlCNNModelCfg, ZRlGroupMLPEncoderModelCfg


# Shared depth encoder
@configclass
class VanillaGruStudentLatentSpecCfg:
    """Depth student with the heightmap teacher's prop encoder and GRU terrain estimate."""

    class_name: str = "proof_rl.models.vanilla_student_gru_model:VanillaGruStudentLatentSpec"
    image_obs_group: str = "depth_image"
    prop_obs_group: str = "prop"
    prop_encoder_cfg: dict = MISSING
    rnn_hidden_dim: int = MISSING
    rnn_num_layers: int = 1
    append_last_obs: bool = True
    append_obs_group: str = "prop"
    cnn_cfg: ZRlCNNModelCfg.CNNCfg = ZRlCNNModelCfg.CNNCfg(
        output_channels=[4, 1],
        kernel_size=[3, 3],
        stride=[1, 1],
        padding="zeros",
        activation="relu",
        global_pool="none",
        norm="layer",
    )
    cnn_projection_cfg: dict | None = {
        "hidden_dims": [128],
        "output_dim": 64,
        "activation": "relu",
    }


# Masked teacher and gated students
@configclass
class ProofMaskedTeacherModelCfg(ZRlGroupMLPEncoderModelCfg):
    """GroupMLP widths for the PROOF heightmap teacher (``mask_obs_group`` gates heightmap latent)."""

    class_name: str = "proof_rl.models.proof_masked_teacher_model:ProofMaskedTeacherEncoderModel"
    prop_obs_group: str = "prop"
    heightmap_obs_group: str = "heightmap"
    mask_obs_group: str = "exterio_mask"


@configclass
class ProofGateGruStudentLatentSpecCfg(VanillaGruStudentLatentSpecCfg):
    """PROOF depth student with detached variance net and hysteresis gate."""

    class_name: str = "proof_rl.models.proof_gate_student_gru_model:ProofGateGruStudentLatentSpec"
    checkpoint_image_encoder: bool = False
    image_batch_size: int = 0
    freeze_prop_normalization: bool = False
    gate_hidden_dims: list[int] = [64, 64]
    gate_activation: str = "elu"
    gate_threshold_range: tuple[float, float] = (0.5, 0.8)
    log_var_hidden_dims: list[int] = [64, 64]
    log_var_activation: str = "elu"
    log_var_clip_range: tuple[float, float] = (-8.0, 5.0)


@configclass
class ProofGateRssmStudentLatentSpecCfg(ProofGateGruStudentLatentSpecCfg):
    """Posterior-mean RSSM memory with a teacher-width terrain readout."""

    class_name: str = "proof_rl.models.proof_gate_student_rssm_model:ProofGateRssmStudentLatentSpec"
    rssm_cfg: dict = {"deter_dim": 128, "stoch_dim": 32}


# Distillation
@configclass
class ProofGateDistillationAlgorithmCfg(ZRlDistillationAlgorithmCfg):
    """MSE action fit plus masked terrain latent, variance NLL, and gate BCE losses."""

    offload_observations: bool = False

    class_name: str = "proof_rl.algorithms.proof_gate_distillation:ProofGateDistillation"
    behavior_loss_coef: float = 1.0
    nll_loss_coef: float = 1.0
    gate_loss_coef: float = 1.0
    latent_loss_coef: float = 1.0
    latent_warmup_iterations: int = 500
    initialize_student_from_teacher: bool = True
    teacher_mask_obs_group: str = "depth_corrupt"
    teacher_exterio_obs_group: str = "heightmap"
    frozen_prop_encoder: bool = True
    student_stochastic_output: bool = False
    use_muon: bool = True
    muon_adamw_weight_decay: float = 0.01
