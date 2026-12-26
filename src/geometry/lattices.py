"""Periodic 3D lattice builders: FCC (octet, 12+6 neighbors) and Simple Cubic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


# Exact 12 first-neighbor offsets in units of half-conventional cell (a/2).
FCC_NN1_HALF_OFFSETS = np.array(
    [
        [1, 1, 0],
        [1, -1, 0],
        [-1, 1, 0],
        [-1, -1, 0],
        [1, 0, 1],
        [1, 0, -1],
        [-1, 0, 1],
        [-1, 0, -1],
        [0, 1, 1],
        [0, 1, -1],
        [0, -1, 1],
        [0, -1, -1],
    ],
    dtype=np.int64,
)

# Exact 6 second-neighbor offsets in units of half-conventional cell (a/2).
FCC_NN2_HALF_OFFSETS = np.array(
    [
        [2, 0, 0],
        [-2, 0, 0],
        [0, 2, 0],
        [0, -2, 0],
        [0, 0, 2],
        [0, 0, -2],
    ],
    dtype=np.int64,
)

FCC_BASIS_HALF = np.array(
    [
        [0, 0, 0],
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 0],
    ],
    dtype=np.int64,
)


def minimum_image_delta(
    p_a: np.ndarray, p_b: np.ndarray, box_size: float
) -> np.ndarray:
    """Periodic minimum-image displacement vector (p_b - p_a)."""
    delta = p_b - p_a
    return delta - box_size * np.round(delta / box_size)


@dataclass
class FCCLattice:
    """Periodic Face-Centered Cubic (octet truss) lattice with 4 * n_cells^3 nodes."""

    n_cells: int
    box_size: float = 1.0

    def __post_init__(self) -> None:
        if self.n_cells < 2:
            raise ValueError("FCCLattice requires n_cells >= 2 for distinct periodic neighbors.")

        self.cell_size = self.box_size / float(self.n_cells)
        self.half_step = self.cell_size * 0.5
        self.period_half = 2 * self.n_cells

        # Generate integer half-cell coordinates and build lookup table.
        coords_half = []
        lookup = {}
        idx = 0
        for cx in range(self.n_cells):
            for cy in range(self.n_cells):
                for cz in range(self.n_cells):
                    base = np.array([2 * cx, 2 * cy, 2 * cz], dtype=np.int64)
                    for b in FCC_BASIS_HALF:
                        c = base + b
                        key = (int(c[0]), int(c[1]), int(c[2]))
                        lookup[key] = idx
                        coords_half.append(c)
                        idx += 1

        self.coords_half = np.asarray(coords_half, dtype=np.int64)
        self.coords = self.coords_half.astype(np.float64) * self.half_step
        self.num_nodes = len(self.coords)

        # Build exact neighbor tables preserving canonical offset ordering.
        self.nn1_idx = np.empty((self.num_nodes, 12), dtype=np.int64)
        self.nn2_idx = np.empty((self.num_nodes, 6), dtype=np.int64)

        for i in range(self.num_nodes):
            c = self.coords_half[i]
            for k, off in enumerate(FCC_NN1_HALF_OFFSETS):
                nc = (c + off) % self.period_half
                self.nn1_idx[i, k] = lookup[(int(nc[0]), int(nc[1]), int(nc[2]))]
            for k, off in enumerate(FCC_NN2_HALF_OFFSETS):
                nc = (c + off) % self.period_half
                self.nn2_idx[i, k] = lookup[(int(nc[0]), int(nc[1]), int(nc[2]))]

        self.nn18_idx = np.concatenate([self.nn1_idx, self.nn2_idx], axis=1)

        # Build unique undirected 1st-neighbor bond list (6 * N bonds).
        edge_map = {}
        edges = []
        self.nn1_edge_idx = np.empty((self.num_nodes, 12), dtype=np.int64)
        for i in range(self.num_nodes):
            for k in range(12):
                j = int(self.nn1_idx[i, k])
                key = (i, j) if i < j else (j, i)
                if key not in edge_map:
                    edge_map[key] = len(edges)
                    edges.append(key)
                self.nn1_edge_idx[i, k] = edge_map[key]

        self.edges = np.asarray(edges, dtype=np.int64)
        self.num_edges = len(self.edges)

        # Physical nearest- and second-neighbor distances.
        self.d1 = self.cell_size / np.sqrt(2.0)
        self.d2 = self.cell_size

        # Exact opposite direction index for symmetry checks.
        self.nn1_opposite = np.empty(12, dtype=np.int64)
        for k, off in enumerate(FCC_NN1_HALF_OFFSETS):
            matches = np.where((FCC_NN1_HALF_OFFSETS == -off).all(axis=1))[0]
            self.nn1_opposite[k] = int(matches[0])

    def neighbor_mask_from_bonds(self, bond_mask: np.ndarray) -> np.ndarray:
        """Map undirected bond active mask [..., num_edges] to directed [..., N, 12]."""
        return bond_mask[..., self.nn1_edge_idx]

    def sample_broken_bonds(
        self, broken_frac: float, rng: np.random.Generator
    ) -> np.ndarray:
        """Return float32 binary mask (1=active, 0=broken) over undirected 1st-order edges."""
        if not (0.0 <= broken_frac < 1.0):
            raise ValueError(f"broken_frac must be in [0, 1), got {broken_frac}")
        mask = np.ones(self.num_edges, dtype=np.float32)
        n_broken = int(round(broken_frac * self.num_edges))
        if n_broken > 0:
            broken_idx = rng.choice(self.num_edges, size=n_broken, replace=False)
            mask[broken_idx] = 0.0
        return mask

    def nn1_vectors(self) -> np.ndarray:
        """Unit/physical displacement vectors to the 12 first neighbors."""
        return FCC_NN1_HALF_OFFSETS.astype(np.float64) * self.half_step

    def nn2_vectors(self) -> np.ndarray:
        """Unit/physical displacement vectors to the 6 second neighbors."""
        return FCC_NN2_HALF_OFFSETS.astype(np.float64) * self.half_step


@dataclass
class CubicLattice:
    """Periodic simple cubic lattice with n_side^3 nodes."""

    n_side: int
    box_size: float = 1.0

    def __post_init__(self) -> None:
        if self.n_side < 3:
            raise ValueError("CubicLattice requires n_side >= 3.")
        self.spacing = self.box_size / float(self.n_side)
        axis = np.arange(self.n_side, dtype=np.float64) * self.spacing
        gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
        self.grid_coords = np.stack([gx, gy, gz], axis=-1)
        self.coords = self.grid_coords.reshape(-1, 3)
        self.num_nodes = len(self.coords)

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.n_side, self.n_side, self.n_side)


def build_matched_lattices(mode: str = "small") -> Tuple[FCCLattice, CubicLattice, int]:
    """Return (fcc_lattice, cubic_lattice, fine_grid_n) with similar node counts."""
    if mode == "small":
        # FCC: 4 * 5^3 = 500 nodes | Cubic: 8^3 = 512 nodes (Δ = 2.3%)
        return FCCLattice(n_cells=5, box_size=1.0), CubicLattice(n_side=8, box_size=1.0), 32
    if mode == "medium":
        # FCC: 4 * 8^3 = 2048 nodes | Cubic: 13^3 = 2197 nodes (Δ = 6.8%)
        return FCCLattice(n_cells=8, box_size=1.0), CubicLattice(n_side=13, box_size=1.0), 48
    if mode == "large":
        # FCC: 4 * 10^3 = 4000 nodes | Cubic: 16^3 = 4096 nodes (Δ = 2.3%)
        return FCCLattice(n_cells=10, box_size=1.0), CubicLattice(n_side=16, box_size=1.0), 64
    raise ValueError(f"Unknown mode '{mode}'. Choose from: small, medium, large.")
