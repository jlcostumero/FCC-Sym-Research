"""Octet (FCC, 12-neighbor) convolutional neural network."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from src.geometry.lattices import FCCLattice


class OctetConvLayer(nn.Module):
    """Convolution over the center node and its 12 FCC first neighbors."""

    def __init__(self, in_channels: int, out_channels: int, use_bond_mask: bool = False) -> None:
        super().__init__()
        self.use_bond_mask = use_bond_mask
        # Distinct directional filter weights for center + 12 FCC neighbors.
        self.self_proj = nn.Linear(in_channels, out_channels, bias=True)
        self.nbr_proj = nn.Linear(12 * in_channels, out_channels, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        nn1_idx: torch.Tensor,
        nbr_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # h: [B, N, C_in]
        h_nbr = h[:, nn1_idx, :]  # [B, N, 12, C_in]
        if self.use_bond_mask and nbr_mask is not None:
            h_nbr = h_nbr * nbr_mask.unsqueeze(-1)
        bsz, num_nodes, _, ch = h_nbr.shape
        return self.self_proj(h) + self.nbr_proj(h_nbr.reshape(bsz, num_nodes, 12 * ch))


class OctetConvNet(nn.Module):
    """Residual FCC 12-neighbor CNN predicting u_{t+1} from (u_{t-1}, u_t)."""

    def __init__(
        self,
        fcc: FCCLattice,
        hidden_dim: int = 16,
        n_layers: int = 3,
        use_bond_mask: bool = False,
    ) -> None:
        super().__init__()
        self.use_bond_mask = use_bond_mask
        self.register_buffer("nn1_idx", torch.from_numpy(fcc.nn1_idx).long(), persistent=True)

        # Input channels: [u_{t-1}, u_t] (+ optional 12-dim active-bond mask per node)
        in_dim = 2 + (12 if use_bond_mask else 0)
        self.stem = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=use_bond_mask) for _ in range(n_layers)]
        )
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        u_prev: torch.Tensor,
        u_curr: torch.Tensor,
        nbr_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # u_prev, u_curr: [B, N]
        if self.use_bond_mask:
            if nbr_mask is None:
                raise ValueError("OctetConvNet with use_bond_mask=True requires nbr_mask.")
            feats = torch.cat([u_prev.unsqueeze(-1), u_curr.unsqueeze(-1), nbr_mask], dim=-1)
        else:
            feats = torch.stack([u_prev, u_curr], dim=-1)

        h = self.act(self.stem(feats))
        for layer in self.layers:
            h = h + self.act(layer(h, self.nn1_idx, nbr_mask=nbr_mask))
        delta_acc = self.head(h).squeeze(-1)
        # Second-order wave residual parameterization shared across all models.
        return 2.0 * u_curr - u_prev + delta_acc
