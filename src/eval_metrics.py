"""Evaluation metrics: 1-step, 20-step rollout, anisotropy, OOD broken bonds, and cost."""

from __future__ import annotations

import time
import tracemalloc
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from src.models.param_match import count_trainable_params


def _nrmse(pred: np.ndarray, target: np.ndarray) -> float:
    """Normalized RMSE: RMSE / (RMS(target) + eps)."""
    diff = pred - target
    rmse = float(np.sqrt(np.mean(diff * diff)))
    denom = float(np.sqrt(np.mean(target * target))) + 1e-8
    return rmse / denom


@torch.no_grad()
def eval_one_step(
    model: nn.Module,
    traj: np.ndarray,
    nbr_mask: Optional[np.ndarray] = None,
    device: str = "cpu",
) -> Dict[str, float]:
    """Evaluate 1-step prediction MSE and NRMSE."""
    dev = torch.device(device)
    model.eval()
    n_traj, n_steps = traj.shape[0], traj.shape[1]
    u_prev = torch.from_numpy(traj[:, :-2].reshape(n_traj * (n_steps - 2), *traj.shape[2:])).to(dev)
    u_curr = torch.from_numpy(traj[:, 1:-1].reshape(n_traj * (n_steps - 2), *traj.shape[2:])).to(dev)
    target = traj[:, 2:].reshape(n_traj * (n_steps - 2), *traj.shape[2:])

    if nbr_mask is not None:
        rep = np.repeat(nbr_mask[:, None, :, :], n_steps - 2, axis=1)
        m = torch.from_numpy(rep.reshape(n_traj * (n_steps - 2), *nbr_mask.shape[1:])).to(dev)
        pred = model(u_prev, u_curr, m).cpu().numpy()
    else:
        pred = model(u_prev, u_curr).cpu().numpy()

    mse = float(np.mean((pred - target) ** 2))
    return {"mse_1": mse, "nrmse_1": _nrmse(pred, target)}


@torch.no_grad()
def eval_rollout(
    model: nn.Module,
    traj: np.ndarray,
    rollout_steps: int = 20,
    nbr_mask: Optional[np.ndarray] = None,
    device: str = "cpu",
) -> Dict[str, object]:
    """Autoregressive rollout from (u_0, u_1) for rollout_steps future frames."""
    dev = torch.device(device)
    model.eval()
    max_steps = min(rollout_steps, traj.shape[1] - 2)
    u_prev = torch.from_numpy(traj[:, 0]).to(dev)
    u_curr = torch.from_numpy(traj[:, 1]).to(dev)
    m_dev = torch.from_numpy(nbr_mask).to(dev) if nbr_mask is not None else None

    per_step_nrmse: List[float] = []
    preds = []
    for k in range(max_steps):
        if m_dev is not None:
            u_next = model(u_prev, u_curr, m_dev)
        else:
            u_next = model(u_prev, u_curr)
        # Guard against rare numerical overflow reporting while keeping raw value visible.
        u_next_np = u_next.cpu().numpy()
        target_np = traj[:, 2 + k]
        step_err = _nrmse(u_next_np, target_np)
        if not np.isfinite(step_err):
            step_err = 1e6
        per_step_nrmse.append(float(step_err))
        preds.append(u_next_np)
        u_prev, u_curr = u_curr, u_next

    preds_arr = np.stack(preds, axis=1)
    targets_arr = traj[:, 2 : 2 + max_steps]
    mse_20 = float(np.mean((preds_arr - targets_arr) ** 2))
    if not np.isfinite(mse_20):
        mse_20 = 1e12
    nrmse_mean = float(np.mean(per_step_nrmse))
    return {
        "mse_rollout": mse_20,
        "nrmse_rollout_mean": nrmse_mean,
        "nrmse_step20": float(per_step_nrmse[-1]),
        "per_step_nrmse": per_step_nrmse,
    }


@torch.no_grad()
def eval_anisotropy(
    model: nn.Module,
    traj: np.ndarray,
    directions: np.ndarray,
    rollout_steps: int = 20,
    nbr_mask: Optional[np.ndarray] = None,
    device: str = "cpu",
) -> Dict[str, object]:
    """Measure directional variation of 20-step NRMSE across wave propagation directions."""
    # Group trajectories by rounded unit direction vector.
    dir_keys: List[tuple] = []
    groups: Dict[tuple, List[int]] = {}
    for i, d in enumerate(directions):
        norm = np.linalg.norm(d) + 1e-12
        du = np.abs(d / norm)
        key = tuple(np.round(du, 2).tolist())
        if key not in groups:
            groups[key] = []
            dir_keys.append(key)
        groups[key].append(i)

    per_dir: Dict[str, float] = {}
    vals: List[float] = []
    for key in dir_keys:
        idxs = groups[key]
        sub_mask = nbr_mask[idxs] if nbr_mask is not None else None
        res = eval_rollout(model, traj[idxs], rollout_steps=rollout_steps, nbr_mask=sub_mask, device=device)
        label = f"[{key[0]:.2f},{key[1]:.2f},{key[2]:.2f}]"
        val = float(res["nrmse_rollout_mean"])
        per_dir[label] = val
        vals.append(val)

    arr = np.asarray(vals, dtype=np.float64)
    mean_v = float(np.mean(arr)) + 1e-12
    std_v = float(np.std(arr))
    return {
        "per_direction": per_dir,
        "anisotropy_std": std_v,
        "anisotropy_cv": std_v / mean_v,
        "anisotropy_max_min_ratio": float(np.max(arr) / (np.min(arr) + 1e-12)),
    }


@torch.no_grad()
def measure_cost(
    model: nn.Module,
    sample_u_prev: np.ndarray,
    sample_u_curr: np.ndarray,
    sample_mask: Optional[np.ndarray] = None,
    device: str = "cpu",
    warmup: int = 8,
    repeats: int = 60,
) -> Dict[str, float]:
    """Measure trainable params, inference latency (ms/step), and peak memory."""
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()
    params = count_trainable_params(model)
    param_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

    u_p = torch.from_numpy(sample_u_prev).to(dev)
    u_c = torch.from_numpy(sample_u_curr).to(dev)
    m_d = torch.from_numpy(sample_mask).to(dev) if sample_mask is not None else None

    for _ in range(warmup):
        if m_d is not None:
            _ = model(u_p, u_c, m_d)
        else:
            _ = model(u_p, u_c)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    lat_ms: List[float] = []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    else:
        tracemalloc.start()

    for _ in range(repeats):
        t0 = time.perf_counter()
        if m_d is not None:
            _ = model(u_p, u_c, m_d)
        else:
            _ = model(u_p, u_c)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    if dev.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
    else:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak_bytes / (1024 ** 2)

    return {
        "params": float(params),
        "param_mb": float(param_mb),
        "latency_ms_median": float(np.median(lat_ms)),
        "latency_ms_p95": float(np.percentile(lat_ms, 95)),
        "peak_mem_mb": float(peak_mb),
    }
