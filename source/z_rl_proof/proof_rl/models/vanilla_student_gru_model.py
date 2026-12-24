"""Depth student that estimates the vanilla heightmap latent with a GRU.

Latent layout matches the vanilla teacher: ``[prop_latent, mu, last_prop]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from tensordict import TensorDict
from z_rl.models.variants.cnn_model import CNNLatentSpec, CNNModel
from z_rl.modules import RNN, EmpiricalNormalization, HiddenState
from z_rl.utils import resolve_obs_temporal_selector

from ..modules.prop_encoder import make_prop_encoder


@dataclass
class VanillaGruStudentLatentSpec(CNNLatentSpec):
    """Teacher prop encoder, depth CNN, and GRU terrain estimate."""

    prop_obs_group: str = "prop"
    prop_encoder_cfg: dict[str, Any] = field(default_factory=dict)
    rnn_hidden_dim: int = 32
    rnn_num_layers: int = 1
    prop_latent_dim: int = field(init=False, repr=False, default=0)
    append_obs_dim: int = field(init=False, repr=False, default=0)

    def validate(self, model: nn.Module) -> None:
        super().validate(model)
        if self.prop_obs_group not in model.obs_groups:
            raise ValueError(f"`prop_obs_group` '{self.prop_obs_group}' not in {list(model.obs_groups)}.")

    def build(self, model: nn.Module) -> nn.Module:
        return VanillaGruLatent(self, model)

    def get_latent_dim(self, model: nn.Module) -> int:
        del model
        return self.prop_latent_dim + self.rnn_hidden_dim + self.append_obs_dim


class VanillaGruStudentVisionModel(CNNModel):
    """Vanilla depth student whose head reads the GRU terrain latent."""

    is_recurrent: bool = True
    latent_spec_class = VanillaGruStudentLatentSpec

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        self.latent_adapter.reset(dones, hidden_state)

    def get_hidden_state(self) -> HiddenState:
        return self.latent_adapter.get_hidden_state()

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        self.latent_adapter.detach_hidden_state(dones)


class VanillaGruLatent(nn.Module):
    """``[prop_latent, estimated_latent, last_prop]``."""

    def __init__(self, spec: VanillaGruStudentLatentSpec, model: nn.Module) -> None:
        super().__init__()
        self.spec = spec
        self.image_encoder = spec._make_cnn_encoder(model)
        prop_dim = int(model.obs_group_shapes[spec.prop_obs_group][-1])
        prop_latent_dim, self.prop_encoder = make_prop_encoder(prop_dim, spec.prop_encoder_cfg)
        self.append_obs = resolve_obs_temporal_selector(
            spec.append_obs_group, "last", model.obs_group_time_slice_map
        )
        spec.prop_latent_dim = prop_latent_dim
        spec.append_obs_dim = self.append_obs.dim
        self.prop_normalizer = EmpiricalNormalization(prop_dim)
        self.rnn = self.make_memory(prop_latent_dim + spec._cnn_latent_dim, spec.rnn_hidden_dim)
        self.group_latent_slices = {
            spec.prop_obs_group: slice(0, prop_latent_dim),
            spec.image_obs_group: slice(prop_latent_dim, prop_latent_dim + spec.rnn_hidden_dim),
        }

    def make_memory(self, input_dim: int, output_dim: int) -> nn.Module:
        return RNN(input_dim, output_dim, num_layers=self.spec.rnn_num_layers, type="gru")

    @property
    def cnn(self) -> nn.Module:
        return self.image_encoder[0]

    def forward(self, obs: TensorDict) -> torch.Tensor:
        prop = self.prop_normalizer(obs[self.spec.prop_obs_group])
        prop_latent = self.prop_encoder(prop)
        cnn_latent = self.image_encoder(obs[self.spec.image_obs_group])
        mu = self.rnn(torch.cat([prop_latent, cnn_latent], dim=-1)).squeeze(0)
        return torch.cat([prop_latent, mu, self.append_obs.select(prop)], dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        self.prop_normalizer.update(obs[self.spec.prop_obs_group])

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        self.rnn.reset(dones, hidden_state)

    def get_hidden_state(self) -> HiddenState:
        return self.rnn.hidden_state

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        self.rnn.detach_hidden_state(dones)
