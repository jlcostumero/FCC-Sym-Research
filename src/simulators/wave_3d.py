"""Benchmark A: 3D isotropic continuous wave equation (4th-order FDTD, periodic)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.geometry.lattices import CubicLattice, FCCLattice
from src.geometry.sampling import sample_trilinear_periodic


def laplacian_4th_order_periodic(u: np.ndarray, h: float) -> np.ndarray:
    """Compute 3D 4th-order central finite-difference Laplacian with periodic BCs."""
    inv = 1.0 / (12.0 * h * h)
    lap = np.zeros_like(u)
    for axis in (0, 1, 2):
        lap += (
            -np.roll(u, 2, axis=axis)
            + 16.0 * np.roll(u, 1, axis=axis)
            - 30.0 * u
            + 16.0 * np.roll(u, -1, axis=axis)
            - np.roll(u, -2, axis=axis)
        )
    return lap * inv


def _periodic_grid_delta(
    grid: np.ndarray, center: np.ndarray, box_size: float
) -> np.ndarray:
    d = grid - center
    return d - box_size * np.round(d / box_size)


def make_grid_coords(fine_n: int, box_size: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    axis = np.arange(fine_n, dtype=np.float64) * (box_size / fine_n)
    return np.meshgrid(axis, axis, axis, indexing="ij")


def gaussian_pulse_ic(
    fine_n: int,
    rng: np.random.Generator,
    box_size: float = 1.0,
    n_pulses_range: Tuple[int, int] = (1, 3),
    sigma_range: Tuple[float, float] = (0.08, 0.14),
    c: float = 1.0,
    direction: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create isotropic Gaussian pulse(s) or a directed traveling wave packet."""
    gx, gy, gz = make_grid_coords(fine_n, box_size)
    u0 = np.zeros((fine_n, fine_n, fine_n), dtype=np.float64)
    v0 = np.zeros_like(u0)

    if direction is not None:
        dvec = np.asarray(direction, dtype=np.float64)
        dvec = dvec / (np.linalg.norm(dvec) + 1e-12)
        center = rng.uniform(0.0, box_size, size=3)
        dx = _periodic_grid_delta(gx, center[0], box_size)
        dy = _periodic_grid_delta(gy, center[1], box_size)
        dz = _periodic_grid_delta(gz, center[2], box_size)
        r2 = dx * dx + dy * dy + dz * dz
        sigma = 0.13
        k_mag = 2.0 * np.pi * 2.0 / box_size
        kvec = k_mag * dvec
        phase = kvec[0] * dx + kvec[1] * dy + kvec[2] * dz
        env = np.exp(-0.5 * r2 / (sigma * sigma))
        u0 = env * np.cos(phase)
        # Traveling wave condition: u(x,t) ~ cos(k.x - omega*t), omega = c*|k|
        v0 = c * k_mag * env * np.sin(phase)
    else:
        n_pulses = int(rng.integers(n_pulses_range[0], n_pulses_range[1] + 1))
        for _ in range(n_pulses):
            center = rng.uniform(0.0, box_size, size=3)
            sigma = float(rng.uniform(sigma_range[0], sigma_range[1]))
            amp = float(rng.uniform(0.6, 1.2) * rng.choice([-1.0, 1.0]))
            dx = _periodic_grid_delta(gx, center[0], box_size)
            dy = _periodic_grid_delta(gy, center[1], box_size)
            dz = _periodic_grid_delta(gz, center[2], box_size)
            r2 = dx * dx + dy * dy + dz * dz
            u0 += amp * np.exp(-0.5 * r2 / (sigma * sigma))

    # Normalize peak amplitude to keep scale uniform across trajectories.
    scale = float(np.max(np.abs(u0))) + 1e-8
    u0 /= scale
    v0 /= scale
    return u0, v0


def simulate_wave_3d(
    u0: np.ndarray,
    v0: np.ndarray,
    n_steps: int,
    c: float = 1.0,
    box_size: float = 1.0,
    substeps: int = 4,
    frame_dt: float = 0.025,
) -> np.ndarray:
    """Simulate 3D wave equation with 4th-order Laplacian and Velocity-Verlet."""
    fine_n = u0.shape[0]
    h = box_size / float(fine_n)
    dt = frame_dt / float(substeps)

    # Stability check for 4th-order 3D Laplacian: max|lambda| = 3 * (64 / (12 h^2)) = 16 / h^2
    # Velocity-Verlet stable when c * dt * sqrt(max|lambda|) < 2 -> c * dt / h < 0.5
    cfl = c * dt / h
    if cfl >= 0.45:
        raise ValueError(f"Unstable CFL={cfl:.3f} >= 0.45; increase substeps or reduce frame_dt.")

    u = u0.astype(np.float64, copy=True)
    v = v0.astype(np.float64, copy=True)
    a = (c * c) * laplacian_4th_order_periodic(u, h)

    traj = np.empty((n_steps, fine_n, fine_n, fine_n), dtype=np.float32)
    traj[0] = u.astype(np.float32)

    for step in range(1, n_steps):
        for _ in range(substeps):
            v = v + 0.5 * dt * a
            u = u + dt * v
            a = (c * c) * laplacian_4th_order_periodic(u, h)
            v = v + 0.5 * dt * a
        traj[step] = u.astype(np.float32)

    return traj


def compute_wave_energy(
    u: np.ndarray, v: np.ndarray, c: float = 1.0, h: float = 1.0
) -> float:
    """Discrete wave energy E = 0.5 * sum(v^2 - c^2 * u * lap(u)) * h^3."""
    lap = laplacian_4th_order_periodic(u, h)
    return float(0.5 * np.sum(v * v - (c * c) * u * lap) * (h ** 3))


def generate_wave_dataset(
    fcc: FCCLattice,
    cubic: CubicLattice,
    fine_n: int,
    n_trajectories: int,
    n_steps: int,
    seed: int,
    directions: Optional[List[np.ndarray]] = None,
    c: float = 1.0,
    substeps: int = 4,
    frame_dt: float = 0.025,
) -> Dict[str, np.ndarray]:
    """Generate fine-grid wave trajectories and sample the exact same field onto FCC and Cubic."""
    rng = np.random.default_rng(seed)
    fcc_traj = np.empty((n_trajectories, n_steps, fcc.num_nodes), dtype=np.float32)
    cubic_traj = np.empty((n_trajectories, n_steps, cubic.n_side, cubic.n_side, cubic.n_side), dtype=np.float32)
    dir_labels = np.zeros((n_trajectories, 3), dtype=np.float32)

    for i in range(n_trajectories):
        dvec = None
        if directions is not None:
            dvec = np.asarray(directions[i % len(directions)], dtype=np.float64)
            dvec = dvec / (np.linalg.norm(dvec) + 1e-12)
            dir_labels[i] = dvec.astype(np.float32)

        u0, v0 = gaussian_pulse_ic(fine_n, rng=rng, box_size=fcc.box_size, c=c, direction=dvec)
        fine_traj = simulate_wave_3d(
            u0, v0, n_steps=n_steps, c=c, box_size=fcc.box_size, substeps=substeps, frame_dt=frame_dt
        )
        fcc_traj[i] = sample_trilinear_periodic(fine_traj, fcc.coords, box_size=fcc.box_size)
        cubic_flat = sample_trilinear_periodic(fine_traj, cubic.coords, box_size=cubic.box_size)
        cubic_traj[i] = cubic_flat.reshape(n_steps, cubic.n_side, cubic.n_side, cubic.n_side)

    return {
        "fcc": fcc_traj,
        "cubic": cubic_traj,
        "directions": dir_labels,
    }
