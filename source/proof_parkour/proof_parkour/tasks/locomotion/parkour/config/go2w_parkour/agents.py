"""Go2W heightmap PPO, depth distillation and recurrent policy fine-tuning."""

from isaaclab.utils import configclass
from proof_rl.rl_cfg import (
    ProofGateDistillationAlgorithmCfg,
    ProofGateGruStudentLatentSpecCfg,
    ProofGateRssmStudentLatentSpecCfg,
    ProofMaskedTeacherModelCfg,
)
from z_rl.adaptor.isaaclab import (
    ZRlComposableModelCfg,
    ZRlDistillationRunnerCfg,
    ZRlEncoderEstimationPpoAlgorithmCfg,
    ZRlMLPModelCfg,
    ZRlOnPolicyRunnerCfg,
    ZRlSymmetryCfg,
)


@configclass
class WheeledPPOCfg(ZRlEncoderEstimationPpoAlgorithmCfg):
    class_name: str = "proof_rl.algorithms.wheeled:WheeledPPO"
    paired_leg_loss_coef: float = 0.05
    support_loss_coef: float = 0.2
    wheel_entropy_scale: float = 0.5


@configclass
class Go2WTeacherRunnerCfg(ZRlOnPolicyRunnerCfg):
    """Train a masked heightmap actor with an unmasked privileged critic."""

    num_steps_per_env = 24
    max_iterations = 5000
    save_interval = 500
    experiment_name = "proof_wf_go2w_heightmap"
    obs_groups: dict[str, list[str]] = {
        "actor": ["prop", "heightmap", "exterio_mask"],
        "critic": ["priv", "heightmap"],
    }
    actor = ProofMaskedTeacherModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        init_weights=0.01,
        encoder_cfgs={
            "prop": {
                "output_dim": 32,
                "hidden_dims": [128, 64],
                "activation": "elu",
                "obs_normalization": True,
                "layer_norm": "pre_activation",
            },
            "heightmap": {
                "output_dim": 32,
                "hidden_dims": [64, 32],
                "activation": "elu",
                "obs_normalization": False,
                "layer_norm": "pre_activation",
            },
        },
        append_obs_group="prop",
        append_last_obs=True,
        distribution_cfg=ZRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = ZRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        init_weights=0.01,
    )
    algorithm = WheeledPPOCfg(
        num_learning_epochs=5,
        num_mini_batches=4,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.01,
        learning_rate=1.0e-3,
        max_grad_norm=1.0,
        use_muon=True,
        use_clipped_value_loss=True,
        schedule="adaptive",
        desired_kl=0.01,
        symmetry_augmentation=True,
        symmetry_cfg=ZRlSymmetryCfg(use_mirror_loss=False, log_mirror_loss=True, mirror_loss_log_interval=100),
        estimation_loss_coef=1.0,
        target_obs_group_name="priv",
        target_obs_term_names=["base_lin_vel"],
    )


_TEACHER = Go2WTeacherRunnerCfg()
_TERRAIN_DIM = _TEACHER.actor.encoder_cfgs["heightmap"]["output_dim"]


def _student(spec_type, class_name):
    return ZRlComposableModelCfg(
        class_name=class_name,
        hidden_dims=_TEACHER.actor.hidden_dims.copy(),
        activation=_TEACHER.actor.activation,
        obs_normalization=_TEACHER.actor.obs_normalization,
        init_weights=0.01,
        latent_spec=spec_type(
            checkpoint_image_encoder=True,
            image_batch_size=256,
            freeze_prop_normalization=True,
            prop_encoder_cfg=dict(_TEACHER.actor.encoder_cfgs["prop"]),
            rnn_hidden_dim=_TERRAIN_DIM,
            cnn_projection_cfg={"hidden_dims": [128], "output_dim": _TERRAIN_DIM, "activation": "relu"},
        ),
    )


@configclass
class Go2WGruRunnerCfg(ZRlDistillationRunnerCfg):
    """Distill teacher actions and terrain features from delayed depth frames."""

    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 500
    experiment_name = "proof_wf_go2w_vision_gru"
    obs_groups: dict[str, list[str]] = {
        "student": ["prop", "depth_image"],
        "teacher": ["prop", "heightmap", "depth_corrupt"],
    }
    student = _student(
        ProofGateGruStudentLatentSpecCfg,
        "proof_rl.models.proof_gate_student_gru_model:ProofGateGruStudentVisionModel",
    )
    # This observation is one for a valid delayed frame and zero for a corrupted frame.
    teacher = _TEACHER.actor.replace(mask_obs_group="depth_corrupt")
    algorithm = ProofGateDistillationAlgorithmCfg(
        class_name="proof_rl.algorithms.wheeled:WheeledDistillation",
        offload_observations=True,
        num_learning_epochs=5,
        learning_rate=1.0e-4,
        gradient_length=24,
        max_grad_norm=1.0,
        behavior_loss_coef=2.0,
        nll_loss_coef=1.0,
        gate_loss_coef=1.0,
        latent_loss_coef=2.0,
        latent_warmup_iterations=500,
        initialize_student_from_teacher=True,
        teacher_mask_obs_group="depth_corrupt",
        frozen_prop_encoder=True,
        student_stochastic_output=False,
        use_muon=True,
    )


@configclass
class Go2WRssmRunnerCfg(Go2WGruRunnerCfg):
    """Replace the GRU with deterministic RSSM memory at the same terrain width."""

    experiment_name = "proof_wf_go2w_vision_rssm"
    student = _student(
        ProofGateRssmStudentLatentSpecCfg,
        "proof_rl.models.proof_gate_student_rssm_model:ProofGateRssmStudentVisionModel",
    )


@configclass
class VisionPPOCfg(ProofGateDistillationAlgorithmCfg):
    """Train the GRU actor using full sequences with a separate privileged critic."""

    class_name: str = "proof_rl.algorithms.vision_ppo:VisionPPO"
    critic_cfg: ZRlMLPModelCfg = _TEACHER.critic.copy()
    num_mini_batches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.2
    desired_kl: float = 0.01
    critic_learning_rate: float = 3.0e-4
    leg_std: float = 0.15
    wheel_std: float = 0.1
    reconstruction_coef: float = 0.05
    estimation_loss_coef: float = 0.1
    support_loss_coef: float = 0.1
    paired_leg_loss_coef: float = 0.05


def configure_vision_ppo(agent):
    """Fine-tune a distilled GRU student without changing its observation or action layout."""
    if not isinstance(agent.student.latent_spec, ProofGateGruStudentLatentSpecCfg) or isinstance(
        agent.student.latent_spec, ProofGateRssmStudentLatentSpecCfg
    ):
        raise ValueError("Vision PPO requires a Go2W GRU student.")
    agent.obs_groups["critic"] = list(_TEACHER.obs_groups["critic"])
    agent.algorithm = VisionPPOCfg(
        offload_observations=True,
        num_learning_epochs=2,
        learning_rate=1.0e-5,
        gradient_length=agent.num_steps_per_env,
        max_grad_norm=1.0,
        behavior_loss_coef=1.0,
        latent_loss_coef=2.0,
        latent_warmup_iterations=0,
        frozen_prop_encoder=False,
        use_muon=False,
    )
