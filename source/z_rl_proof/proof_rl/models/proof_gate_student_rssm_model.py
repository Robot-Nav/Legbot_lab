"""PROOF depth student with posterior-mean RSSM memory."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch.nn as nn

from ..modules.rssm_memory import DeterministicRSSMMemory
from .proof_gate_student_gru_model import (
    ProofGateGruLatent,
    ProofGateGruStudentLatentSpec,
    ProofGateGruStudentVisionModel,
)


@dataclass
class ProofGateRssmStudentLatentSpec(ProofGateGruStudentLatentSpec):
    """RSSM features project to the teacher terrain width, ``rnn_hidden_dim``."""

    rssm_cfg: dict[str, Any] = field(default_factory=lambda: {"deter_dim": 128, "stoch_dim": 32})

    def build(self, model: nn.Module) -> nn.Module:
        return ProofGateRssmLatent(self, model)


class ProofGateRssmStudentVisionModel(ProofGateGruStudentVisionModel):
    """PROOF vision student that gates the RSSM terrain estimate before the action head."""

    latent_spec_class = ProofGateRssmStudentLatentSpec


class ProofGateRssmLatent(ProofGateGruLatent):
    def make_memory(self, input_dim: int, output_dim: int) -> nn.Module:
        return DeterministicRSSMMemory(
            input_dim,
            output_dim,
            deter_dim=self.spec.rssm_cfg["deter_dim"],
            stoch_dim=self.spec.rssm_cfg["stoch_dim"],
        )
