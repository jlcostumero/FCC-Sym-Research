"""Shared, unbiased training loop for all neural architectures."""

from __future__ import annotations

import copy
import random
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_step_tensors(
    traj: np.ndarray, nbr_mask: Optional[np.ndarray] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Build (u_{t-1}, u_t, u_{t+1}, optional nbr_mask) step triplets from trajectories."""
    # traj: [M, T, ...]
    n_traj, n_steps = traj.shape[0], traj.shape[1]
    if n_steps < 3:
        raise ValueError(f"Need at least 3 time steps per trajectory, got {n_steps}")

    u_prev = traj[:, :-2].reshape(n_traj * (n_steps - 2), *traj.shape[2:])
    u_curr = traj[:, 1:-1].reshape(n_traj * (n_steps - 2), *traj.shape[2:])
    u_next = traj[:, 2:].reshape(n_traj * (n_steps - 2), *traj.shape[2:])

    t_prev = torch.from_numpy(u_prev.astype(np.float32, copy=False))
    t_curr = torch.from_numpy(u_curr.astype(np.float32, copy=False))
    t_next = torch.from_numpy(u_next.astype(np.float32, copy=False))

    t_mask: Optional[torch.Tensor] = None
    if nbr_mask is not None:
        # Repeat static bond mask for each step in its trajectory.
        rep = np.repeat(nbr_mask[:, None, :, :], n_steps - 2, axis=1)
        rep = rep.reshape(n_traj * (n_steps - 2), *nbr_mask.shape[1:])
        t_mask = torch.from_numpy(rep.astype(np.float32, copy=False))

    return t_prev, t_curr, t_next, t_mask


def train_model(
    model: nn.Module,
    train_traj: np.ndarray,
    val_traj: np.ndarray,
    train_mask: Optional[np.ndarray] = None,
    val_mask: Optional[np.ndarray] = None,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
    device: str = "cpu",
) -> Tuple[nn.Module, Dict[str, float]]:
    """Train model with identical budget and return best validation checkpoint + stats."""
    set_seed(seed)
    dev = torch.device(device)
    model = model.to(dev)

    tr_prev, tr_curr, tr_next, tr_m = build_step_tensors(train_traj, train_mask)
    va_prev, va_curr, va_next, va_m = build_step_tensors(val_traj, val_mask)

    if tr_m is not None:
        train_ds = TensorDataset(tr_prev, tr_curr, tr_next, tr_m)
    else:
        train_ds = TensorDataset(tr_prev, tr_curr, tr_next)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    loss_fn = nn.MSELoss()

    va_prev = va_prev.to(dev)
    va_curr = va_curr.to(dev)
    va_next = va_next.to(dev)
    va_m_dev = va_m.to(dev) if va_m is not None else None

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_batches = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if tr_m is not None:
                bp, bc, bn, bm = batch
                pred = model(bp.to(dev), bc.to(dev), bm.to(dev))
            else:
                bp, bc, bn = batch
                pred = model(bp.to(dev), bc.to(dev))
            loss = loss_fn(pred, bn.to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1

        scheduler.step()

        model.eval()
        with torch.no_grad():
            if va_m_dev is not None:
                va_pred = model(va_prev, va_curr, va_m_dev)
            else:
                va_pred = model(va_prev, va_curr)
            va_loss = float(loss_fn(va_pred, va_next).item())

        if va_loss < best_val:
            best_val = va_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, {
        "best_val_mse": best_val,
        "best_epoch": float(best_epoch),
        "train_seconds": elapsed,
    }
