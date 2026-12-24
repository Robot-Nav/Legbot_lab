from __future__ import annotations

from typing import Any

import torch.nn as nn
from z_rl.modules import MLP


def make_prop_encoder(input_dim: int, cfg: dict[str, Any]) -> tuple[int, nn.Module]:
    """Build the same prop MLP the heightmap teacher uses."""
    encoder_cfg = dict(cfg)
    output_dim = int(encoder_cfg.pop("output_dim"))
    hidden_dims = encoder_cfg.pop("hidden_dims", ())
    activation = encoder_cfg.pop("activation", "elu")
    layer_norm = encoder_cfg.pop("layer_norm", None)
    encoder_cfg.pop("obs_normalization", None)
    if encoder_cfg:
        raise ValueError(f"Unsupported prop encoder configuration keys: {list(encoder_cfg)}")
    if not hidden_dims:
        raise ValueError("The teacher prop encoder is an MLP and requires `hidden_dims`.")
    return output_dim, MLP(
        input_dim,
        output_dim,
        hidden_dims,
        activation,
        layer_norm=layer_norm,
        first_non_muon=True,
        last_non_muon=True,
    )
