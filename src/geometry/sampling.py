"""Periodic trilinear interpolation from a fine 3D grid onto arbitrary node coordinates."""

from __future__ import annotations

import numpy as np


def sample_trilinear_periodic(
    field_3d: np.ndarray, coords: np.ndarray, box_size: float = 1.0
) -> np.ndarray:
    """Sample a periodic 3D field [..., Nx, Ny, Nz] at coords [M, 3] in [0, box_size)^3."""
    if field_3d.ndim < 3:
        raise ValueError(f"Expected field_3d.ndim >= 3, got {field_3d.ndim}")
    nx, ny, nz = field_3d.shape[-3:]
    leading_shape = field_3d.shape[:-3]

    # Map coordinates into continuous grid indices.
    scaled = np.empty_like(coords, dtype=np.float64)
    scaled[:, 0] = (coords[:, 0] % box_size) / box_size * nx
    scaled[:, 1] = (coords[:, 1] % box_size) / box_size * ny
    scaled[:, 2] = (coords[:, 2] % box_size) / box_size * nz

    i0 = np.floor(scaled[:, 0]).astype(np.int64) % nx
    j0 = np.floor(scaled[:, 1]).astype(np.int64) % ny
    k0 = np.floor(scaled[:, 2]).astype(np.int64) % nz

    i1 = (i0 + 1) % nx
    j1 = (j0 + 1) % ny
    k1 = (k0 + 1) % nz

    tx = (scaled[:, 0] - np.floor(scaled[:, 0])).astype(field_3d.dtype)
    ty = (scaled[:, 1] - np.floor(scaled[:, 1])).astype(field_3d.dtype)
    tz = (scaled[:, 2] - np.floor(scaled[:, 2])).astype(field_3d.dtype)

    wx0, wx1 = 1.0 - tx, tx
    wy0, wy1 = 1.0 - ty, ty
    wz0, wz1 = 1.0 - tz, tz

    out = (
        field_3d[..., i0, j0, k0] * (wx0 * wy0 * wz0)
        + field_3d[..., i1, j0, k0] * (wx1 * wy0 * wz0)
        + field_3d[..., i0, j1, k0] * (wx0 * wy1 * wz0)
        + field_3d[..., i1, j1, k0] * (wx1 * wy1 * wz0)
        + field_3d[..., i0, j0, k1] * (wx0 * wy0 * wz1)
        + field_3d[..., i1, j0, k1] * (wx1 * wy0 * wz1)
        + field_3d[..., i0, j1, k1] * (wx0 * wy1 * wz1)
        + field_3d[..., i1, j1, k1] * (wx1 * wy1 * wz1)
    )
    return out.reshape(leading_shape + (coords.shape[0],))
