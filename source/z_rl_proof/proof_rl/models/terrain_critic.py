"""Shared privileged critic with a scalar value head for each terrain group."""

import torch
from z_rl.models.composition.adapters import ObsLatentAdapter
from z_rl.models.mlp_model import MLPModel
from z_rl.modules import MLP, EmpiricalNormalization


class _CriticNormalization(EmpiricalNormalization):
    """Leave the final terrain ID untouched in both the statistics and the forward pass."""

    def update(self, x):
        super().update(x[..., :-1])

    def forward(self, x):
        return torch.cat((super().forward(x[..., :-1]), x[..., -1:]), dim=-1)


class _ValueHeads(MLP):
    def forward(self, x):
        # The final linear layer stores one row per head. The ID only selects a row.
        values = super().forward(x[..., :-1])
        return values.gather(-1, x[..., -1:].long())


class TerrainCritic(MLPModel):
    """Return one value per state so PPO and GAE keep their scalar interfaces."""

    def build_latent_adapter(self):
        expected = ("priv", "heightmap", "terrain_group")
        if tuple(self.obs_groups) != expected or self.obs_group_shapes["terrain_group"] != (1,):
            raise ValueError("TerrainCritic expects priv, heightmap and a scalar terrain_group in that order.")
        if self.obs_normalization is False:
            return super().build_latent_adapter()
        options = {} if self.obs_normalization is True else self.obs_normalization
        return ObsLatentAdapter(self.obs_groups, _CriticNormalization(self.obs_dim - 1, **options))

    def build_head(self, input_dim, output_dim, hidden_dims, activation):
        if output_dim != 1 or self.distribution is not None:
            raise ValueError("TerrainCritic predicts a single deterministic state value.")
        return _ValueHeads(
            input_dim - 1,
            4,
            hidden_dims,
            activation,
            layer_norm=self.layer_norm,
            first_non_muon=True,
            last_non_muon=True,
        )
