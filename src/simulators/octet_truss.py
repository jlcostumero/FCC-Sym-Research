"""Benchmark B: Octet (FCC) scalar spring-mass lattice with variable broken bonds."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.geometry.lattices import FCCLattice, minimum_image_delta


def compute_octet_accel(
    u: np.ndarray,
    fcc: FCCLattice,
    nbr_mask: np.ndarray,
    stiffness: float = 1.0,
    mass: float = 1.0,
) -> np.ndarray:
    """Compute nodal accelerations: a_i = (k/m) * sum_j b_ij * (u_j - u_i)."""
    diff = u[fcc.nn1_idx] - u[:, None]
    return (stiffness / mass) * np.sum(nbr_mask * diff, axis=1)


def compute_octet_energy(
    u: np.ndarray,
    v: np.ndarray,
    fcc: FCCLattice,
    bond_mask: np.ndarray,
    stiffness: float = 1.0,
    mass: float = 1.0,
) -> float:
    """Total mechanical energy of the FCC spring-mass system."""
    ke = 0.5 * mass * float(np.sum(v * v))
    du = u[fcc.edges[:, 1]] - u[fcc.edges[:, 0]]
    pe = 0.5 * stiffness * float(np.sum(bond_mask * du * du))
    return ke + pe


def octet_pulse_ic(
    fcc: FCCLattice,
    rng: np.random.Generator,
    direction: Optional[np.ndarray] = None,
    sigma_factor: float = 1.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create localized pulse or directed wave packet on the FCC nodes."""
    center = rng.uniform(0.0, fcc.box_size, size=3)
    delta = minimum_image_delta(center[None, :], fcc.coords, fcc.box_size)
    r2 = np.sum(delta * delta, axis=1)
    sigma = sigma_factor * fcc.d1

    if direction is not None:
        dvec = np.asarray(direction, dtype=np.float64)
        dvec = dvec / (np.linalg.norm(dvec) + 1e-12)
        k_mag = 2.0 * np.pi * 1.5 / fcc.box_size
        phase = delta @ (k_mag * dvec)
        env = np.exp(-0.5 * r2 / (sigma * sigma))
        u0 = env * np.cos(phase)
        v0 = 0.5 * k_mag * fcc.d1 * env * np.sin(phase)
    else:
        n_pulses = int(rng.integers(1, 3))
        u0 = np.zeros(fcc.num_nodes, dtype=np.float64)
        v0 = np.zeros(fcc.num_nodes, dtype=np.float64)
        for _ in range(n_pulses):
            c_i = rng.uniform(0.0, fcc.box_size, size=3)
            amp = float(rng.uniform(0.6, 1.2) * rng.choice([-1.0, 1.0]))
            sig = float(rng.uniform(0.95, 1.35) * fcc.d1)
            d_i = minimum_image_delta(c_i[None, :], fcc.coords, fcc.box_size)
            u0 += amp * np.exp(-0.5 * np.sum(d_i * d_i, axis=1) / (sig * sig))

    scale = float(np.max(np.abs(u0))) + 1e-8
    u0 /= scale
    v0 /= scale
    return u0, v0


def simulate_octet_truss(
    u0: np.ndarray,
    v0: np.ndarray,
    fcc: FCCLattice,
    bond_mask: np.ndarray,
    n_steps: int,
    stiffness: float = 1.0,
    mass: float = 1.0,
    substeps: int = 8,
    frame_dt: float = 0.35,
) -> np.ndarray:
    """Symplectic Velocity-Verlet integration on the FCC octet truss."""
    dt = frame_dt / float(substeps)
    # Max eigenvalue of unweighted 12-regular FCC Laplacian is 16.
    # Velocity-Verlet stability requires dt * sqrt(16 * k / m) < 2 -> dt * sqrt(k/m) < 0.5
    omega_dt = dt * np.sqrt(16.0 * stiffness / mass)
    if omega_dt >= 1.8:
        raise ValueError(f"Unstable Verlet step omega_max*dt={omega_dt:.3f} >= 1.8")

    nbr_mask = fcc.neighbor_mask_from_bonds(bond_mask).astype(np.float64)
    u = u0.astype(np.float64, copy=True)
    v = v0.astype(np.float64, copy=True)
    a = compute_octet_accel(u, fcc, nbr_mask, stiffness=stiffness, mass=mass)

    traj = np.empty((n_steps, fcc.num_nodes), dtype=np.float32)
    traj[0] = u.astype(np.float32)

    for step in range(1, n_steps):
        for _ in range(substeps):
            v = v + 0.5 * dt * a
            u = u + dt * v
            a = compute_octet_accel(u, fcc, nbr_mask, stiffness=stiffness, mass=mass)
            v = v + 0.5 * dt * a
        traj[step] = u.astype(np.float32)

    return traj


def generate_octet_dataset(
    fcc: FCCLattice,
    n_trajectories: int,
    n_steps: int,
    broken_fracs: List[float],
    seed: int,
    directions: Optional[List[np.ndarray]] = None,
    stiffness: float = 1.0,
    mass: float = 1.0,
    substeps: int = 8,
    frame_dt: float = 0.35,
) -> Dict[str, np.ndarray]:
    """Generate octet spring-mass trajectories with variable broken-bond masks."""
    rng = np.random.default_rng(seed)
    traj_arr = np.empty((n_trajectories, n_steps, fcc.num_nodes), dtype=np.float32)
    bond_masks = np.empty((n_trajectories, fcc.num_edges), dtype=np.float32)
    nbr_masks = np.empty((n_trajectories, fcc.num_nodes, 12), dtype=np.float32)
    frac_arr = np.empty(n_trajectories, dtype=np.float32)
    dir_labels = np.zeros((n_trajectories, 3), dtype=np.float32)

    for i in range(n_trajectories):
        bf = float(broken_fracs[i % len(broken_fracs)])
        bm = fcc.sample_broken_bonds(bf, rng=rng)
        dvec = None
        if directions is not None:
            dvec = np.asarray(directions[i % len(directions)], dtype=np.float64)
            dvec = dvec / (np.linalg.norm(dvec) + 1e-12)
            dir_labels[i] = dvec.astype(np.float32)

        u0, v0 = octet_pulse_ic(fcc, rng=rng, direction=dvec)
        traj_arr[i] = simulate_octet_truss(
            u0,
            v0,
            fcc=fcc,
            bond_mask=bm,
            n_steps=n_steps,
            stiffness=stiffness,
            mass=mass,
            substeps=substeps,
            frame_dt=frame_dt,
        )
        bond_masks[i] = bm
        nbr_masks[i] = fcc.neighbor_mask_from_bonds(bm)
        frac_arr[i] = bf

    return {
        "fcc": traj_arr,
        "bond_mask": bond_masks,
        "nbr_mask": nbr_masks,
        "broken_frac": frac_arr,
        "directions": dir_labels,
    }
