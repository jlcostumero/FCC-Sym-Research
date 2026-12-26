"""Benchmark B reference: Graph neural network over 1st + 2nd FCC neighbors (18)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from src.geometry.lattices import FCCLattice


class Graph18Layer(nn.Module):
    """Message-passing layer over 12 first neighbors and 6 second neighbors.

    Mathematically identical to Linear([h_i, h_j - h_i, e_act, e_typ]) -> GELU -> sum,
    but factored so heavy matmuls run on [B, N, C] nodes instead of [B, N, 18, 2C+2] edges.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.lin_self = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.lin_nbr = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_edge = nn.Linear(2, hidden_dim, bias=False)
        self.act = nn.GELU()
        self.upd = nn.Linear(2 * hidden_dim, hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        nn18_idx: torch.Tensor,
        active_18: torch.Tensor,
        edge_type_18: torch.Tensor,
    ) -> torch.Tensor:
        # h: [B, N, C]
        bsz, num_nodes, _ = h.shape
        p_self = self.lin_self(h)  # [B, N, C]
        p_nbr_base = self.lin_nbr(h)  # [B, N, C]
        p_nbr_j = p_nbr_base[:, nn18_idx, :]  # [B, N, 18, C]
        diff_proj = p_nbr_j - p_nbr_base.unsqueeze(2)

        e_act = active_18.unsqueeze(-1)  # [B, N, 18, 1]
        e_typ = edge_type_18.view(1, 1, 18, 1).expand(bsz, num_nodes, 18, 1)
        e_proj = self.lin_edge(torch.cat([e_act, e_typ], dim=-1))

        msg = self.act(p_self.unsqueeze(2) + diff_proj + e_proj) * e_act
        agg = msg.sum(dim=2)
        return self.upd(torch.cat([h, agg], dim=-1))


class Graph18Net(nn.Module):
    """Residual GNN over FCC nodes with 18 neighbors (12 first + 6 second)."""

    def __init__(
        self,
        fcc: FCCLattice,
        hidden_dim: int = 24,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.register_buffer("nn18_idx", torch.from_numpy(fcc.nn18_idx).long(), persistent=True)
        edge_type = torch.cat([torch.ones(12), torch.zeros(6)], dim=0)
        self.register_buffer("edge_type_18", edge_type, persistent=True)

        # Input features: [u_{t-1}, u_t, intact_ratio_nn1, 12-dim bond mask]
        self.stem = nn.Linear(15, hidden_dim)
        self.layers = nn.ModuleList([Graph18Layer(hidden_dim) for _ in range(n_layers)])
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        u_prev: torch.Tensor,
        u_curr: torch.Tensor,
        nbr_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if nbr_mask is None:
            raise ValueError("Graph18Net requires nbr_mask [B, N, 12].")
        bsz, num_nodes, _ = nbr_mask.shape
        intact_ratio = nbr_mask.mean(dim=-1, keepdim=True)
        feats = torch.cat(
            [u_prev.unsqueeze(-1), u_curr.unsqueeze(-1), intact_ratio, nbr_mask],
            dim=-1,
        )
        ones_nn2 = torch.ones((bsz, num_nodes, 6), dtype=nbr_mask.dtype, device=nbr_mask.device)
        active_18 = torch.cat([nbr_mask, ones_nn2], dim=-1)

        h = self.act(self.stem(feats))
        for layer in self.layers:
            h = h + self.act(layer(h, self.nn18_idx, active_18, self.edge_type_18))
        delta_acc = self.head(h).squeeze(-1)
        return 2.0 * u_curr - u_prev + delta_acc
