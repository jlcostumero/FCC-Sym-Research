"""Hybrid architectures combining OctetConv (12), CubicCNN3D (27), and Graph18Net (18).

Supports:
- Horizontal (parallel branches fused via learnable gate)
- Vertical (series cascades in both directions)
- Combined (interleaved alternating layers)
for both Benchmark A (FCC <-> Cubic via fixed periodic RBF transfer matrices)
and Benchmark B (shared FCC nodes with zero interpolation overhead).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.geometry.lattices import CubicLattice, FCCLattice, minimum_image_delta
from src.models.graph_18 import Graph18Layer
from src.models.octet_conv import OctetConvLayer
from src.models.param_match import count_trainable_params, find_best_hidden_dim


def build_periodic_transfer_matrices(
    fcc: FCCLattice, cubic: CubicLattice, k_nearest: int = 8
) -> Tuple[np.ndarray, np.ndarray]:
    """Build fixed row-normalized RBF transfer matrices: FCC->Cubic and Cubic->FCC."""
    box = fcc.box_size
    sigma = 0.75 * max(fcc.d1, cubic.spacing)

    def _make_w(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        w = np.zeros((dst.shape[0], src.shape[0]), dtype=np.float32)
        for i in range(dst.shape[0]):
            delta = minimum_image_delta(src, dst[i : i + 1], box)
            dist2 = np.sum(delta * delta, axis=1)
            nn_idx = np.argpartition(dist2, k_nearest)[:k_nearest]
            weights = np.exp(-0.5 * dist2[nn_idx] / (sigma * sigma))
            weights /= np.sum(weights) + 1e-12
            w[i, nn_idx] = weights.astype(np.float32)
        return w

    w_f2c = _make_w(fcc.coords, cubic.coords)  # [N_cubic, N_fcc]
    w_c2f = _make_w(cubic.coords, fcc.coords)  # [N_fcc, N_cubic]
    return w_f2c, w_c2f


class _CubicResBlock(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(
            hidden_dim, hidden_dim, kernel_size=3, padding=1, padding_mode="circular"
        )
        self.act = nn.GELU()

    def forward(self, h_grid: torch.Tensor) -> torch.Tensor:
        return h_grid + self.act(self.conv(h_grid))


# ---------------------------------------------------------------------------
# Benchmark A hybrids (FCC <-> Cubic, evaluated on FCC nodes)
# ---------------------------------------------------------------------------


class _HybridABase(nn.Module):
    def __init__(
        self, fcc: FCCLattice, cubic: CubicLattice, w_f2c: np.ndarray, w_c2f: np.ndarray
    ) -> None:
        super().__init__()
        self.cubic_shape = cubic.shape
        self.register_buffer("nn1_idx", torch.from_numpy(fcc.nn1_idx).long(), persistent=True)
        self.register_buffer("w_f2c", torch.from_numpy(w_f2c).float(), persistent=True)
        self.register_buffer("w_c2f", torch.from_numpy(w_c2f).float(), persistent=True)

    def to_cubic(self, h_fcc: torch.Tensor) -> torch.Tensor:
        # h_fcc: [B, N_fcc, C] -> [B, C, Nx, Ny, Nz]
        h_c = torch.einsum("mn,bnc->bmc", self.w_f2c, h_fcc)
        bsz, _, ch = h_c.shape
        nx, ny, nz = self.cubic_shape
        return h_c.permute(0, 2, 1).contiguous().view(bsz, ch, nx, ny, nz)

    def to_fcc(self, h_grid: torch.Tensor) -> torch.Tensor:
        # h_grid: [B, C, Nx, Ny, Nz] -> [B, N_fcc, C]
        bsz, ch, _, _, _ = h_grid.shape
        h_c = h_grid.view(bsz, ch, -1).permute(0, 2, 1).contiguous()
        return torch.einsum("nm,bmc->bnc", self.w_c2f, h_c)


class HybridAHorizontal(_HybridABase):
    """Parallel OctetConv(12) + CubicCNN3D(27) fused via learnable gate."""

    def __init__(
        self,
        fcc: FCCLattice,
        cubic: CubicLattice,
        w_f2c: np.ndarray,
        w_c2f: np.ndarray,
        hidden_dim: int = 10,
    ) -> None:
        super().__init__(fcc, cubic, w_f2c, w_c2f)
        self.act = nn.GELU()
        self.stem_o = nn.Linear(2, hidden_dim)
        self.stem_c = nn.Conv3d(2, hidden_dim, kernel_size=1)
        self.o_layers = nn.ModuleList(
            [OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=False) for _ in range(2)]
        )
        self.c_layers = nn.ModuleList([_CubicResBlock(hidden_dim) for _ in range(2)])
        self.gate = nn.Parameter(torch.tensor(0.0))
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self, u_prev: torch.Tensor, u_curr: torch.Tensor, nbr_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        feats_f = torch.stack([u_prev, u_curr], dim=-1)
        h_o = self.act(self.stem_o(feats_f))
        for layer in self.o_layers:
            h_o = h_o + self.act(layer(h_o, self.nn1_idx))

        feats_c = self.to_cubic(feats_f)
        h_c = self.act(self.stem_c(feats_c))
        for block in self.c_layers:
            h_c = block(h_c)
        h_c_on_f = self.to_fcc(h_c)

        alpha = torch.sigmoid(self.gate)
        h = alpha * h_o + (1.0 - alpha) * h_c_on_f
        return 2.0 * u_curr - u_prev + self.head(h).squeeze(-1)


class HybridAVerticalOC(_HybridABase):
    """Series cascade: OctetConv (2 layers) -> CubicCNN3D (1 block)."""

    def __init__(
        self,
        fcc: FCCLattice,
        cubic: CubicLattice,
        w_f2c: np.ndarray,
        w_c2f: np.ndarray,
        hidden_dim: int = 12,
    ) -> None:
        super().__init__(fcc, cubic, w_f2c, w_c2f)
        self.act = nn.GELU()
        self.stem = nn.Linear(2, hidden_dim)
        self.o1 = OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=False)
        self.o2 = OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=False)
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


class HybridAVerticalCO(_HybridABase):
    """Series cascade: CubicCNN3D (1 block) -> OctetConv (2 layers)."""

    def __init__(
        self,
        fcc: FCCLattice,
        cubic: CubicLattice,
        w_f2c: np.ndarray,
        w_c2f: np.ndarray,
        hidden_dim: int = 12,
    ) -> None:
        super().__init__(fcc, cubic, w_f2c, w_c2f)
        self.act = nn.GELU()
        self.stem = nn.Conv3d(2, hidden_dim, kernel_size=1)
        self.c1 = _CubicResBlock(hidden_dim)
        self.o1 = OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=False)
        self.o2 = OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=False)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self, u_prev: torch.Tensor, u_curr: torch.Tensor, nbr_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        feats_c = self.to_cubic(torch.stack([u_prev, u_curr], dim=-1))
        h = self.to_fcc(self.c1(self.act(self.stem(feats_c))))
        h = h + self.act(self.o1(h, self.nn1_idx))
        h = h + self.act(self.o2(h, self.nn1_idx))
        return 2.0 * u_curr - u_prev + self.head(h).squeeze(-1)


class HybridACombined(_HybridABase):
    """Interleaved: OctetConv -> CubicCNN3D -> OctetConv."""

    def __init__(
        self,
        fcc: FCCLattice,
        cubic: CubicLattice,
        w_f2c: np.ndarray,
        w_c2f: np.ndarray,
        hidden_dim: int = 12,
    ) -> None:
        super().__init__(fcc, cubic, w_f2c, w_c2f)
        self.act = nn.GELU()
        self.stem = nn.Linear(2, hidden_dim)
        self.o1 = OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=False)
        self.c1 = _CubicResBlock(hidden_dim)
        self.o2 = OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=False)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self, u_prev: torch.Tensor, u_curr: torch.Tensor, nbr_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.act(self.stem(torch.stack([u_prev, u_curr], dim=-1)))
        h = h + self.act(self.o1(h, self.nn1_idx))
        h = self.to_fcc(self.c1(self.to_cubic(h)))
        h = h + self.act(self.o2(h, self.nn1_idx))
        return 2.0 * u_curr - u_prev + self.head(h).squeeze(-1)


# ---------------------------------------------------------------------------
# Benchmark B hybrids (shared FCC nodes, zero interpolation overhead)
# ---------------------------------------------------------------------------


class _HybridBBase(nn.Module):
    def __init__(self, fcc: FCCLattice) -> None:
        super().__init__()
        self.register_buffer("nn1_idx", torch.from_numpy(fcc.nn1_idx).long(), persistent=True)
        self.register_buffer("nn18_idx", torch.from_numpy(fcc.nn18_idx).long(), persistent=True)
        edge_type = torch.cat([torch.ones(12), torch.zeros(6)], dim=0)
        self.register_buffer("edge_type_18", edge_type, persistent=True)

    def _build_inputs(
        self, u_prev: torch.Tensor, u_curr: torch.Tensor, nbr_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, num_nodes, _ = nbr_mask.shape
        intact_ratio = nbr_mask.mean(dim=-1, keepdim=True)
        feats = torch.cat(
            [u_prev.unsqueeze(-1), u_curr.unsqueeze(-1), intact_ratio, nbr_mask], dim=-1
        )
        ones_nn2 = torch.ones((bsz, num_nodes, 6), dtype=nbr_mask.dtype, device=nbr_mask.device)
        active_18 = torch.cat([nbr_mask, ones_nn2], dim=-1)
        return feats, active_18


class HybridBHorizontal(_HybridBBase):
    """Parallel OctetConv(12) + Graph18Net(18) fused via learnable gate."""

    def __init__(self, fcc: FCCLattice, hidden_dim: int = 14) -> None:
        super().__init__(fcc)
        self.act = nn.GELU()
        self.stem_o = nn.Linear(15, hidden_dim)
        self.stem_g = nn.Linear(15, hidden_dim)
        self.o_layers = nn.ModuleList(
            [OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=True) for _ in range(2)]
        )
        self.g_layers = nn.ModuleList([Graph18Layer(hidden_dim) for _ in range(2)])
        self.gate = nn.Parameter(torch.tensor(0.0))
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self, u_prev: torch.Tensor, u_curr: torch.Tensor, nbr_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if nbr_mask is None:
            raise ValueError("HybridBHorizontal requires nbr_mask.")
        feats, active_18 = self._build_inputs(u_prev, u_curr, nbr_mask)
        h_o = self.act(self.stem_o(feats))
        for layer in self.o_layers:
            h_o = h_o + self.act(layer(h_o, self.nn1_idx, nbr_mask=nbr_mask))

        h_g = self.act(self.stem_g(feats))
        for layer in self.g_layers:
            h_g = h_g + self.act(layer(h_g, self.nn18_idx, active_18, self.edge_type_18))

        alpha = torch.sigmoid(self.gate)
        h = alpha * h_o + (1.0 - alpha) * h_g
        return 2.0 * u_curr - u_prev + self.head(h).squeeze(-1)


class HybridBVerticalOG(_HybridBBase):
    """Series cascade: OctetConv (2 layers) -> Graph18Layer (1 layer)."""

    def __init__(self, fcc: FCCLattice, hidden_dim: int = 16) -> None:
        super().__init__(fcc)
        self.act = nn.GELU()
        self.stem = nn.Linear(15, hidden_dim)
        self.o1 = OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=True)
        self.o2 = OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=True)
        self.g1 = Graph18Layer(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self, u_prev: torch.Tensor, u_curr: torch.Tensor, nbr_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if nbr_mask is None:
            raise ValueError("HybridBVerticalOG requires nbr_mask.")
        feats, active_18 = self._build_inputs(u_prev, u_curr, nbr_mask)
        h = self.act(self.stem(feats))
        h = h + self.act(self.o1(h, self.nn1_idx, nbr_mask=nbr_mask))
        h = h + self.act(self.o2(h, self.nn1_idx, nbr_mask=nbr_mask))
        h = h + self.act(self.g1(h, self.nn18_idx, active_18, self.edge_type_18))
        return 2.0 * u_curr - u_prev + self.head(h).squeeze(-1)


class HybridBVerticalGO(_HybridBBase):
    """Series cascade: Graph18Layer (1 layer) -> OctetConv (2 layers)."""

    def __init__(self, fcc: FCCLattice, hidden_dim: int = 16) -> None:
        super().__init__(fcc)
        self.act = nn.GELU()
        self.stem = nn.Linear(15, hidden_dim)
        self.g1 = Graph18Layer(hidden_dim)
        self.o1 = OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=True)
        self.o2 = OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self, u_prev: torch.Tensor, u_curr: torch.Tensor, nbr_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if nbr_mask is None:
            raise ValueError("HybridBVerticalGO requires nbr_mask.")
        feats, active_18 = self._build_inputs(u_prev, u_curr, nbr_mask)
        h = self.act(self.stem(feats))
        h = h + self.act(self.g1(h, self.nn18_idx, active_18, self.edge_type_18))
        h = h + self.act(self.o1(h, self.nn1_idx, nbr_mask=nbr_mask))
        h = h + self.act(self.o2(h, self.nn1_idx, nbr_mask=nbr_mask))
        return 2.0 * u_curr - u_prev + self.head(h).squeeze(-1)


class HybridBCombined(_HybridBBase):
    """Interleaved: OctetConv -> Graph18Layer -> OctetConv."""

    def __init__(self, fcc: FCCLattice, hidden_dim: int = 16) -> None:
        super().__init__(fcc)
        self.act = nn.GELU()
        self.stem = nn.Linear(15, hidden_dim)
        self.o1 = OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=True)
        self.g1 = Graph18Layer(hidden_dim)
        self.o2 = OctetConvLayer(hidden_dim, hidden_dim, use_bond_mask=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self, u_prev: torch.Tensor, u_curr: torch.Tensor, nbr_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if nbr_mask is None:
            raise ValueError("HybridBCombined requires nbr_mask.")
        feats, active_18 = self._build_inputs(u_prev, u_curr, nbr_mask)
        h = self.act(self.stem(feats))
        h = h + self.act(self.o1(h, self.nn1_idx, nbr_mask=nbr_mask))
        h = h + self.act(self.g1(h, self.nn18_idx, active_18, self.edge_type_18))
        h = h + self.act(self.o2(h, self.nn1_idx, nbr_mask=nbr_mask))
        return 2.0 * u_curr - u_prev + self.head(h).squeeze(-1)


def build_hybrid_registry(
    fcc: FCCLattice,
    cubic: CubicLattice,
    w_f2c: np.ndarray,
    w_c2f: np.ndarray,
    target_a: int = 11570,
    target_b: int = 11633,
    tol: float = 0.08,
) -> Dict[str, Dict]:
    """Match hidden_dim of all 8 hybrid architectures close to the pure baselines."""
    builders_a = {
        "hyb_a_horiz": lambda d: HybridAHorizontal(fcc, cubic, w_f2c, w_c2f, hidden_dim=d),
        "hyb_a_vert_oc": lambda d: HybridAVerticalOC(fcc, cubic, w_f2c, w_c2f, hidden_dim=d),
        "hyb_a_vert_co": lambda d: HybridAVerticalCO(fcc, cubic, w_f2c, w_c2f, hidden_dim=d),
        "hyb_a_combined": lambda d: HybridACombined(fcc, cubic, w_f2c, w_c2f, hidden_dim=d),
    }
    builders_b = {
        "hyb_b_horiz": lambda d: HybridBHorizontal(fcc, hidden_dim=d),
        "hyb_b_vert_og": lambda d: HybridBVerticalOG(fcc, hidden_dim=d),
        "hyb_b_vert_go": lambda d: HybridBVerticalGO(fcc, hidden_dim=d),
        "hyb_b_combined": lambda d: HybridBCombined(fcc, hidden_dim=d),
    }

    registry: Dict[str, Dict] = {}
    for key, fn in builders_a.items():
        dim, params = find_best_hidden_dim(fn, target_params=target_a, min_dim=4, max_dim=48)
        rel = abs(params - target_a) / max(target_a, 1)
        if rel > tol:
            raise ValueError(f"{key} param diff {rel*100:.2f}% > {tol*100:.1f}% (got {params})")
        registry[key] = {"bench": "A", "hidden_dim": dim, "params": params, "builder": fn}

    for key, fn in builders_b.items():
        dim, params = find_best_hidden_dim(fn, target_params=target_b, min_dim=4, max_dim=48)
        rel = abs(params - target_b) / max(target_b, 1)
        if rel > tol:
            raise ValueError(f"{key} param diff {rel*100:.2f}% > {tol*100:.1f}% (got {params})")
        registry[key] = {"bench": "B", "hidden_dim": dim, "params": params, "builder": fn}

    return registry
