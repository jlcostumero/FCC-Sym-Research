"""Multi-step autoregressive rollout training loop (fair across all architectures)."""

from __future__ import annotations

import copy
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.train import set_seed


def build_rollout_windows(
    traj: np.ndarray, horizon: int = 4, stride: int = 1, nbr_mask: Optional[np.ndarray] = None
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Build sliding windows of length (2 + horizon) from trajectories [M, T, ...]."""
    n_traj, n_steps = traj.shape[0], traj.shape[1]
    win_len = 2 + horizon
    if n_steps < win_len:
        raise ValueError(f"Need n_steps >= {win_len}, got {n_steps}")

    windows = []
    masks = []
    for t in range(0, n_steps - win_len + 1, max(stride, 1)):
        windows.append(traj[:, t : t + win_len])
        if nbr_mask is not None:
            masks.append(nbr_mask)

    w_arr = np.concatenate(windows, axis=0).astype(np.float32, copy=False)
    t_win = torch.from_numpy(w_arr)
    t_mask = torch.from_numpy(np.concatenate(masks, axis=0).astype(np.float32, copy=False)) if nbr_mask is not None else None
    return t_win, t_mask


def train_model_rollout(
    model: nn.Module,
    train_traj: np.ndarray,
    val_traj: np.ndarray,
    train_mask: Optional[np.ndarray] = None,
    val_mask: Optional[np.ndarray] = None,
    horizon: int = 4,
    stride: int = 1,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
    device: str = "cpu",
) -> Tuple[nn.Module, Dict[str, float]]:
    """Train model identically with multi-step autoregressive MSE loss."""
    set_seed(seed)
    dev = torch.device(device)
    model = model.to(dev)

    tr_win, tr_m = build_rollout_windows(train_traj, horizon=horizon, stride=stride, nbr_mask=train_mask)
    va_win, va_m = build_rollout_windows(val_traj, horizon=horizon, stride=stride, nbr_mask=val_mask)

    train_ds = TensorDataset(tr_win, tr_m) if tr_m is not None else TensorDataset(tr_win)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    loss_fn = nn.MSELoss()

    va_win = va_win.to(dev)
    va_m_dev = va_m.to(dev) if va_m is not None else None

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            if tr_m is not None:
                bw, bm = batch[0].to(dev), batch[1].to(dev)
            else:
                bw, bm = batch[0].to(dev), None

            u_p, u_c = bw[:, 0], bw[:, 1]
            loss = torch.zeros((), device=dev)
            for s in range(horizon):
                u_next = model(u_p, u_c, bm) if bm is not None else model(u_p, u_c)
                loss = loss + loss_fn(u_next, bw[:, 2 + s])
                u_p, u_c = u_c, u_next
            loss = loss / float(horizon)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            u_p, u_c = va_win[:, 0], va_win[:, 1]
            vloss = torch.zeros((), device=dev)
            for s in range(horizon):
                u_next = model(u_p, u_c, va_m_dev) if va_m_dev is not None else model(u_p, u_c)
                vloss = vloss + loss_fn(u_next, va_win[:, 2 + s])
                u_p, u_c = u_c, u_next
            va_val = float((vloss / float(horizon)).item())

        if va_val < best_val:
            best_val = va_val
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, {
        "best_val_mse": best_val,
        "best_epoch": float(best_epoch),
        "train_seconds": elapsed,
    }
