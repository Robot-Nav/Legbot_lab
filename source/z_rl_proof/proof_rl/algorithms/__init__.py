"""Algorithm extensions for PROOF parkour."""

from .proof_gate_distillation import ProofGateDistillation
from .vanilla_student_distillation import VanillaStudentDistillation

__all__ = [
    "ProofGateDistillation",
    "VanillaStudentDistillation",
]
