"""Proof-MoE actors share a gated residual head for heightmap PPO and depth distillation."""

from dataclasses import replace

import torch
from torch import nn
from z_rl.modules import MLP, MoE
from z_rl.utils import get_param

from .proof_gate_student_gru_model import ProofGateGruStudentVisionModel
from .proof_gate_student_rssm_model import ProofGateRssmStudentVisionModel
from .proof_masked_teacher_model import ProofMaskedTeacherEncoderModel


class LatentMoEHead(nn.Module):
    """Mix motion features before a single action decoder.

    The adapters supply [proprioception, latest frame, gated terrain, gate].
    The final scalar only switches the residual. A valid zero terrain vector
    and a closed visual gate must remain distinguishable.
    """

    def __init__(self, input_dim, output_dim, hidden_dims, activation, num_experts=4):
        super().__init__()
        if num_experts < 1 or len(hidden_dims) < 2:
            raise ValueError("Expected at least one expert and two shared hidden layers.")
        features, width = input_dim - 1, hidden_dims[-1]
        self.base = MLP(
            features, width, hidden_dims[:-1], activation, last_activation=activation, first_non_muon=True
        )
        self.mixture = MoE(features, width, num_experts, expert_hidden_dims=(64,), activation=activation)
        self.decoder = nn.Linear(width, output_dim)
        self.decoder.weight._non_muon = True
        self.mixture.gate.weight._non_muon = True
        # Stacked expert biases are matrices, but should still use AdamW.
        for bias in self.mixture.experts.biases:
            bias._non_muon = True

    def init_weights(self, gain):
        """Keep the small action gain at the decoder so the shared branch starts active."""
        self.base.init_weights(1.0)
        nn.init.orthogonal_(self.decoder.weight, gain=get_param(gain, -1))
        nn.init.zeros_(self.decoder.bias)

    def routing_weights(self, latent: torch.Tensor) -> torch.Tensor:
        """Recompute the weights for a specific batch, independent of replay or checkpoint order."""
        return self.mixture.gate(latent[..., :-1]).float().softmax(dim=-1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        features, gate = latent[..., :-1], latent[..., -1:]
        return self.decoder(self.base(features) + gate * self.mixture(features))


class _MoEActor:
    """Install an identical, transferable actor head on the teacher and both students."""

    def __init__(self, *args, num_experts=4, **kwargs):
        self.num_experts = num_experts
        super().__init__(*args, **kwargs)

    def build_latent_adapter(self):
        # Copy the spec in case a baseline model reuses the original instance.
        self.latent_spec = replace(self.latent_spec, append_gate=True)
        return super().build_latent_adapter()

    def build_head(self, input_dim, output_dim, hidden_dims, activation):
        return LatentMoEHead(input_dim, output_dim, hidden_dims, activation, self.num_experts)


class MoETeacher(_MoEActor, ProofMaskedTeacherEncoderModel):
    """The episode mask or delayed frame validity bit gates both terrain and residual."""

    def as_onnx(self, verbose=False):
        from .latent_moe_export import TeacherExport

        return TeacherExport(self)


class MoEStudent(_MoEActor, ProofGateGruStudentVisionModel):
    """The GRU student's hysteresis gate controls both terrain and residual."""

    def as_onnx(self, verbose=False):
        from .latent_moe_export import StudentExport

        return StudentExport(self)


class MoERssmStudent(_MoEActor, ProofGateRssmStudentVisionModel):
    """Use RSSM posterior means with the same teacher head and visual fallback."""

    def as_onnx(self, verbose=False):
        from .latent_moe_export import RssmStudentExport

        return RssmStudentExport(self)
