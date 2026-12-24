from __future__ import annotations

import torch
import torch.nn as nn
from z_rl.modules.rssm import RSSMTransition


class DeterministicRSSMMemory(RSSMTransition):
    """RSSM-like deterministic state estimation memory compatible with ``z_rl.modules.RNN``."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        deter_dim: int,
        stoch_dim: int,
    ) -> None:
        super().__init__(
            embed_dim=input_dim,
            action_dim=0,
            deter_dim=deter_dim,
            stoch_dim=stoch_dim,
            input_projection_cfg=None,
        )
        # Posterior mean over the deterministic state and current observation embedding.
        self.posterior_mean = nn.Sequential(
            nn.Linear(deter_dim + input_dim, stoch_dim),
            nn.LayerNorm(stoch_dim),
            nn.SiLU(),
        )
        # Bounded terrain latent readout.
        self.output_projection = nn.Sequential(
            nn.Linear(deter_dim + stoch_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.SiLU(),
        )
        self.hidden_state: tuple[torch.Tensor, torch.Tensor] | None = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Advance memory by one step and return shape ``[1, batch, output_dim]``."""
        if self.hidden_state is None:
            deter = input.new_zeros(input.shape[0], self.deter_dim)
            stoch = input.new_zeros(input.shape[0], self.stoch_dim)
        else:
            deter, stoch = self.hidden_state
            deter, stoch = deter.squeeze(0), stoch.squeeze(0)
        output, deter, stoch = self.step(input, deter, stoch)
        self.hidden_state = (deter.unsqueeze(0), stoch.unsqueeze(0))
        return output.unsqueeze(0)

    def step(
        self, input: torch.Tensor, deter: torch.Tensor, stoch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the terrain estimate and next states for one observation."""
        deter = self.advance(deter, stoch)
        stoch = self.posterior_mean(torch.cat((deter, input), dim=-1))
        output = torch.tanh(self.output_projection(torch.cat((deter, stoch), dim=-1)))
        return output, deter, stoch

    def reset(
        self, dones: torch.Tensor | None = None, hidden_state: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> None:
        """Restore a snapshot, clear all state, or reset completed environments."""
        if dones is not None and hidden_state is not None:
            raise ValueError("Pass either dones or hidden_state, not both.")
        if dones is None:
            self.hidden_state = hidden_state
        elif self.hidden_state is not None:
            done = dones.reshape(1, -1, 1).bool()
            self.hidden_state = tuple(torch.where(done, 0.0, value) for value in self.hidden_state)

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        """Truncate gradients for all or selected environments, preserving snapshots."""
        if self.hidden_state is None:
            return
        if dones is None:
            self.hidden_state = (self.hidden_state[0].detach(), self.hidden_state[1].detach())
        else:
            done = dones.reshape(1, -1, 1).bool()
            self.hidden_state = (
                torch.where(done, self.hidden_state[0].detach(), self.hidden_state[0]),
                torch.where(done, self.hidden_state[1].detach(), self.hidden_state[1]),
            )
