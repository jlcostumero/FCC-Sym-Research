"""Oh-equivariant (symmetric cuboctahedral) Octet convolutions & Spatial-Gate Hybrid."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.geometry.lattices import CubicLattice, FCCLattice
from src.models.graph_18 import Graph18Layer
from src.models.hybrids import _CubicResBlock, _HybridABase


class OctetSymConvLayer(nn.Module):
    """Exact Oh-equivariant convolution over the 12 vertices of the cuboctahedron (FCC).

    Uses symmetric invariants across all 12 neighbors:
    - center state h_i
    - discrete FCC Laplacian: sum_j b_ij * (h_j - h_i)
    - active-degree-normalized neighbor mean
    - mean |h_j - h_i| (rotationally invariant gradient magnitude)
    """

    def __init__(self, hidden_dim: int, use_bond_mask: bool = False) -> None:
        super().__init__()
        self.use_bond_mask = use_bond_mask
        self.proj = nn.Linear(4 * hidden_dim, hidden_dim, bias=True)

    def forward(
        self,
        h: torch.Tensor,
        nn1_idx: torch.Tensor,
        nbr_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # h: [B, N, C]
        h_nbr = h[:, nn1_idx, :]  # [B, N, 12, C]
        diff = h_nbr - h.unsqueeze(2)
        if self.use_bond_mask and nbr_mask is not None:
            w = nbr_mask.unsqueeze(-1)  # [B, N, 12, 1]
            deg = w.sum(dim=2).clamp(min=1.0)
            lap = (w * diff).sum(dim=2)
            nbr_mean = (w * h_nbr).sum(dim=2) / deg
            abs_diff = (w * diff.abs()).sum(dim=2) / deg
        else:
            lap = diff.sum(dim=2)
            nbr_mean = h_nbr.mean(dim=2)
            abs_diff = diff.abs().mean(dim=2)
        feats = torch.cat([h, lap, nbr_mean, abs_diff], dim=-1)
        return self.proj(feats)


class OctetSymConvNet(nn.Module):
    """Residual Oh-equivariant FCC network predicting u_{t+1} from (u_{t-1}, u_t)."""

    def __init__(
        self,
        fcc: FCCLattice,
        hidden_dim: int = 24,
        n_layers: int = 3,
        use_bond_mask: bool = False,
    ) -> None:
        super().__init__()
        self.use_bond_mask = use_bond_mask
        self.register_buffer("nn1_idx", torch.from_numpy(fcc.nn1_idx).long(), persistent=True)

        # Even in Benchmark B, only pass Oh-invariant node scalar (intact degree ratio),
        # never an ordered 12-vector that breaks rotational symmetry!
        in_dim = 3 if use_bond_mask else 2
        self.stem = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [OctetSymConvLayer(hidden_dim, use_bond_mask=use_bond_mask) for _ in range(n_layers)]
        )
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        u_prev: torch.Tensor,
        u_curr: torch.Tensor,
        nbr_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.use_bond_mask:
            if nbr_mask is None:
                raise ValueError("OctetSymConvNet with use_bond_mask=True requires nbr_mask.")
            intact_ratio = nbr_mask.mean(dim=-1, keepdim=True)
            feats = torch.cat([u_prev.unsqueeze(-1), u_curr.unsqueeze(-1), intact_ratio], dim=-1)
        else:
            feats = torch.stack([u_prev, u_curr], dim=-1)

        h = self.act(self.stem(feats))
        for layer in self.layers:
            h = h + self.act(layer(h, self.nn1_idx, nbr_mask=nbr_mask))
        delta_acc = self.head(h).squeeze(-1)
        return 2.0 * u_curr - u_prev + delta_acc


class OctetSymConservativeNet(nn.Module):
    """Physics-structured FCC network: explicit positive-stiffness Laplacian + Oh residual."""

    def __init__(self, fcc: FCCLattice, hidden_dim: int = 24, n_layers: int = 3) -> None:
        super().__init__()
        self.register_buffer("nn1_idx", torch.from_numpy(fcc.nn1_idx).long(), persistent=True)
        # Learnable effective wave coupling c_eff = softplus(raw_k) > 0
        self.raw_k = nn.Parameter(torch.tensor(-2.0))
        self.stem = nn.Linear(3, hidden_dim)
        self.layers = nn.ModuleList(
            [OctetSymConvLayer(hidden_dim, use_bond_mask=True) for _ in range(n_layers)]
        )
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)
        # Initialize residual correction small so early training starts near physical wave operator.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        u_prev: torch.Tensor,
        u_curr: torch.Tensor,
        nbr_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if nbr_mask is None:
            raise ValueError("OctetSymConservativeNet requires nbr_mask.")
        # Exact symmetric spring Laplacian term: k_eff * sum_j b_ij * (u_j - u_i)
        u_nbr = u_curr[:, self.nn1_idx]
        lap_phys = (nbr_mask * (u_nbr - u_curr.unsqueeze(-1))).sum(dim=-1)
        k_eff = F.softplus(self.raw_k)

        intact_ratio = nbr_mask.mean(dim=-1, keepdim=True)
        feats = torch.cat([u_prev.unsqueeze(-1), u_curr.unsqueeze(-1), intact_ratio], dim=-1)
        h = self.act(self.stem(feats))
        for layer in self.layers:
            h = h + self.act(layer(h, self.nn1_idx, nbr_mask=nbr_mask))
        corr = self.head(h).squeeze(-1)
        return 2.0 * u_curr - u_prev + k_eff * lap_phys + corr


class HybridAVerticalSymOC(_HybridABase):
    """Benchmark A: Oh-equivariant Octet (2 layers) -> CubicCNN3D (1 block)."""

    def __init__(
        self,
        fcc: FCCLattice,
        cubic: CubicLattice,
        w_f2c,
        w_c2f,
        hidden_dim: int = 16,
    ) -> None:
        super().__init__(fcc, cubic, w_f2c, w_c2f)
        self.act = nn.GELU()
        self.stem = nn.Linear(2, hidden_dim)
        self.o1 = OctetSymConvLayer(hidden_dim, use_bond_mask=False)
        self.o2 = OctetSymConvLayer(hidden_dim, use_bond_mask=False)
        self.c1 = _CubicResBlock(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self, u_prev: torch.Tensor, u_curr: torch.Tensor, nbr_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.act(self.stem(torch.stack([u_prev, u_curr], dim=-1)))
        h = h + self.act(self.o1(h, self.nn1_idx))
        h = h + self.act(self.o2(h, self.nn1_idx))
        h = self.to_fcc(self.c1(self.to_cubic(h)))
        return 2.0 * u_curr - u_prev + self.head(h).squeeze(-1)


class HybridBSpatialGate(nn.Module):
    """Benchmark B: Per-node adaptive Spatial Gate fusing OctetSymConv(12) & Graph18(18)."""

    def __init__(self, fcc: FCCLattice, hidden_dim: int = 18) -> None:
        super().__init__()
        self.register_buffer("nn1_idx", torch.from_numpy(fcc.nn1_idx).long(), persistent=True)
        self.register_buffer("nn18_idx", torch.from_numpy(fcc.nn18_idx).long(), persistent=True)
        edge_type = torch.cat([torch.ones(12), torch.zeros(6)], dim=0)
        self.register_buffer("edge_type_18", edge_type, persistent=True)

        self.act = nn.GELU()
        # Symmetric branch (Oh-equivariant, sees intact ratio)
        self.stem_sym = nn.Linear(3, hidden_dim)
        self.o1 = OctetSymConvLayer(hidden_dim, use_bond_mask=True)
        self.o2 = OctetSymConvLayer(hidden_dim, use_bond_mask=True)

        # Graph18 branch (1st + 2nd neighbors, directional/broken-bond aware)
        self.stem_g = nn.Linear(15, hidden_dim)
        self.g1 = Graph18Layer(hidden_dim)
        self.g2 = Graph18Layer(hidden_dim)

        # Per-node spatial gate conditioned on intact ratio & both branch representations
        self.gate_mlp = nn.Linear(2 * hidden_dim + 1, 1)
        self.raw_k = nn.Parameter(torch.tensor(-2.0))
        self.head = nn.Linear(hidden_dim, 1)
        self.last_gate_mean: float = 0.5

    def forward(
        self,
        u_prev: torch.Tensor,
        u_curr: torch.Tensor,
        nbr_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if nbr_mask is None:
            raise ValueError("HybridBSpatialGate requires nbr_mask.")
        bsz, num_nodes, _ = nbr_mask.shape
        intact_ratio = nbr_mask.mean(dim=-1, keepdim=True)
        broken_ratio = 1.0 - intact_ratio

        # Explicit conservative wave backbone shared across nodes
        u_nbr = u_curr[:, self.nn1_idx]
        lap_phys = (nbr_mask * (u_nbr - u_curr.unsqueeze(-1))).sum(dim=-1)
        k_eff = F.softplus(self.raw_k)

        # Branch 1: Oh-equivariant OctetSymConv
        f_sym = torch.cat([u_prev.unsqueeze(-1), u_curr.unsqueeze(-1), intact_ratio], dim=-1)
        h_s = self.act(self.stem_sym(f_sym))
        h_s = h_s + self.act(self.o1(h_s, self.nn1_idx, nbr_mask=nbr_mask))
        h_s = h_s + self.act(self.o2(h_s, self.nn1_idx, nbr_mask=nbr_mask))

        # Branch 2: Graph18
        f_g = torch.cat([u_prev.unsqueeze(-1), u_curr.unsqueeze(-1), intact_ratio, nbr_mask], dim=-1)
        ones_nn2 = torch.ones((bsz, num_nodes, 6), dtype=nbr_mask.dtype, device=nbr_mask.device)
        active_18 = torch.cat([nbr_mask, ones_nn2], dim=-1)
        h_g = self.act(self.stem_g(f_g))
        h_g = h_g + self.act(self.g1(h_g, self.nn18_idx, active_18, self.edge_type_18))
        h_g = h_g + self.act(self.g2(h_g, self.nn18_idx, active_18, self.edge_type_18))

        # Per-node gate: alpha -> 1 favors OctetSymConv, alpha -> 0 favors Graph18
        alpha = torch.sigmoid(self.gate_mlp(torch.cat([h_s, h_g, broken_ratio], dim=-1)))
        self.last_gate_mean = float(alpha.detach().mean().item())
        h = alpha * h_s + (1.0 - alpha) * h_g
        return 2.0 * u_curr - u_prev + k_eff * lap_phys + self.head(h).squeeze(-1)
