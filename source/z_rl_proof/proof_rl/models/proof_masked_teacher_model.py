from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from tensordict import TensorDict
from z_rl.models.composition.adapters import GroupObsLatentAdapter
from z_rl.models.variants.group_mlp_encoder_model import GroupMLPEncoderModel, GroupMLPLatentSpec


@dataclass
class ProofMaskedTeacherLatentSpec(GroupMLPLatentSpec):
    """``GroupMLPLatentSpec`` for prop and heightmap, plus a scalar heightmap mask."""

    prop_obs_group: str = "prop"
    heightmap_obs_group: str = "heightmap"
    mask_obs_group: str = "exterio_mask"
    append_gate: bool = False

    def get_latent_dim(self, model: nn.Module) -> int:
        return super().get_latent_dim(model) + int(self.append_gate)

    def validate(self, model: nn.Module) -> None:
        encoded = {self.prop_obs_group, self.heightmap_obs_group}
        if set(model.obs_groups) != encoded | {self.mask_obs_group} or set(self.encoder_cfgs) != encoded:
            raise ValueError(
                f"Expected obs_groups={sorted(encoded | {self.mask_obs_group})} and encoder_cfgs={sorted(encoded)}."
            )
        if not self.append_last_obs or self.append_obs_group != self.prop_obs_group:
            raise ValueError(f"PROOF heightmap actor appends the last '{self.prop_obs_group}' frame.")
        if model.obs_group_shapes[self.mask_obs_group] != (1,):
            raise ValueError(
                f"'{self.mask_obs_group}' must have shape (1,), got {model.obs_group_shapes[self.mask_obs_group]}."
            )

    def build(self, model: nn.Module) -> nn.Module:
        actor_groups = model.obs_groups
        model.obs_groups = [self.prop_obs_group, self.heightmap_obs_group]
        try:
            adapter = super().build(model)
        finally:
            model.obs_groups = actor_groups
        return ProofMaskedTeacherLatent(
            adapter,
            prop_group=self.prop_obs_group,
            heightmap_group=self.heightmap_obs_group,
            mask_group=self.mask_obs_group,
            obs_groups=list(actor_groups),
            obs_group_dims=tuple(int(model.obs_group_shapes[g][-1]) for g in actor_groups),
            append_gate=self.append_gate,
        )


class ProofMaskedTeacherEncoderModel(GroupMLPEncoderModel):
    """PROOF heightmap teacher: ``[prop_latent, last_prop, tanh(heightmap_latent) * mask]``."""

    latent_spec_class = ProofMaskedTeacherLatentSpec


class ProofMaskedTeacherLatent(nn.Module):
    """GroupMLP latents with a tanh-bounded, masked heightmap branch."""

    def __init__(
        self,
        adapter: GroupObsLatentAdapter,
        prop_group: str,
        heightmap_group: str,
        mask_group: str,
        obs_groups: list[str],
        obs_group_dims: tuple[int, ...],
        append_gate: bool = False,
    ) -> None:
        super().__init__()
        self.adapter = adapter
        self.prop_group = prop_group
        self.heightmap_group = heightmap_group
        self.mask_group = mask_group
        self.obs_groups = obs_groups
        self.obs_group_dims = obs_group_dims
        self.append_gate = append_gate

        p = adapter.group_latent_slices[prop_group]
        h = adapter.group_latent_slices[heightmap_group]
        prop_dim, hm_dim, append_dim = p.stop - p.start, h.stop - h.start, adapter.append_obs.dim
        self.group_latent_slices = {
            prop_group: slice(0, prop_dim),
            heightmap_group: slice(prop_dim + append_dim, prop_dim + append_dim + hm_dim),
        }

    def forward(self, obs: TensorDict) -> torch.Tensor:
        prop = self.adapter.obs_normalizers[self.prop_group](obs[self.prop_group])
        heightmap = self.adapter.obs_normalizers[self.heightmap_group](obs[self.heightmap_group])
        prop_latent = self.adapter.encoders[self.prop_group](prop)
        heightmap_latent = self.adapter.encoders[self.heightmap_group](heightmap).tanh()
        gate = obs[self.mask_group]
        parts = (prop_latent, self.adapter.append_obs.select(prop), heightmap_latent * gate)
        return torch.cat((*parts, gate) if self.append_gate else parts, dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        self.adapter.update_normalization(obs)
