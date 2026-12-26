"""Benchmark A reference: 3D cubic CNN (3x3x3 circular convolutions)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class CubicCNN3D(nn.Module):
    """Residual 3D CNN (3x3x3 periodic convs) predicting u_{t+1} from (u_{t-1}, u_t)."""

    def __init__(self, hidden_dim: int = 12, n_layers: int = 3) -> None:
        super().__init__()
        self.stem = nn.Conv3d(2, hidden_dim, kernel_size=1)
        self.layers = nn.ModuleList(
            [
                nn.Conv3d(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=3,
                    padding=1,
                    padding_mode="circular",
                )
                for _ in range(n_layers)
            ]
        )
        self.act = nn.GELU()
        self.head = nn.Conv3d(hidden_dim, 1, kernel_size=1)

    def forward(
        self,
        u_prev: torch.Tensor,
        u_curr: torch.Tensor,
        nbr_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # u_prev, u_curr: [B, Nx, Ny, Nz]
        feats = torch.stack([u_prev, u_curr], dim=1)  # [B, 2, Nx, Ny, Nz]
        h = self.act(self.stem(feats))
        for layer in self.layers:
            h = h + self.act(layer(h))
        delta_acc = self.head(h).squeeze(1)
        return 2.0 * u_curr - u_prev + delta_acc
