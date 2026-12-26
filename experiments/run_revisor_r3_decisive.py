"""Reviewer R3 Decisive GPU Experiment:
1. Decisive Control: Cubic-Sym6 (S=1, hidden=43, 11,397 params — IDENTICAL width & descriptors to FCC-Sym12!)
   on Medium (15 paired seeds 0..14) and Large (5 seeds 0..4), plus paired Wilcoxon/Welch tests vs FCC-Sym12.
2. Learned k_s & CFL stability audit across Cubic-Sym6, FCC-Sym12, FCC-Sym18, Cubic-Sym27.
3. Strict [h, lap_s] Post-Sampling 3D Denoising (5 seeds, ~4,000 nodes, zero abs_mean) across all 6 Oh lattices
   so that every experiment in the paper uses the exact same unified descriptor family.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from src.eval_metrics import eval_one_step, eval_rollout
from src.geometry.lattices import CubicLattice, FCCLattice
from src.models.param_match import count_trainable_params, find_best_hidden_dim
from src.simulators.wave_3d import generate_wave_dataset
from src.train_rollout import train_model_rollout


def _cubic_shells(n: int):
    idx_map = np.arange(n * n * n, dtype=np.int64).reshape(n, n, n)
    faces, edges, corners = [], [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                m = abs(dx) + abs(dy) + abs(dz)
                if m == 0:
                    continue
                r = np.roll(np.roll(np.roll(idx_map, -dx, 0), -dy, 1), -dz, 2).reshape(-1)
                if m == 1:
                    faces.append(r)
                elif m == 2:
                    edges.append(r)
                else:
                    corners.append(r)
    return np.stack(faces, 1), np.stack(edges, 1), np.stack(corners, 1)


def _build_bcc_lattice(n: int) -> tuple[np.ndarray, np.ndarray]:
    coords = []
    for ix in range(n):
        for iy in range(n):
            for iz in range(n):
                coords.append([ix / n, iy / n, iz / n])
                coords.append([(ix + 0.5) / n, (iy + 0.5) / n, (iz + 0.5) / n])
    coords = np.asarray(coords, dtype=np.float32)
    idx_map = np.arange(2 * n * n * n, dtype=np.int64).reshape(n, n, n, 2)
    nbrs = np.zeros((2 * n * n * n, 8), dtype=np.int64)
    for ix in range(n):
        for iy in range(n):
            for iz in range(n):
                i0 = idx_map[ix, iy, iz, 0]
                i1 = idx_map[ix, iy, iz, 1]
                c0, c1 = [], []
                for dx in (0, -1):
                    for dy in (0, -1):
                        for dz in (0, -1):
                            c0.append(idx_map[(ix + dx) % n, (iy + dy) % n, (iz + dz) % n, 1])
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            c1.append(idx_map[(ix + dx) % n, (iy + dy) % n, (iz + dz) % n, 0])
                nbrs[i0] = c0
                nbrs[i1] = c1
    return coords, nbrs


class StrictMultiShellWaveNet(nn.Module):
    def __init__(self, shell_indices: List[np.ndarray], hidden_dim: int, n_layers: int = 3) -> None:
        super().__init__()
        self.n_shells = len(shell_indices)
        for s_idx, arr in enumerate(shell_indices):
            self.register_buffer(f"idx_{s_idx}", torch.from_numpy(arr).long())
        init_vals = [-2.0] + [-3.0] * (self.n_shells - 1)
        self.raw_k = nn.Parameter(torch.tensor(init_vals, dtype=torch.float32))
        self.stem = nn.Linear(2, hidden_dim)
        self.layers = nn.ModuleList([nn.Linear((1 + self.n_shells) * hidden_dim, hidden_dim) for _ in range(n_layers)])
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _shells(self) -> List[torch.Tensor]:
        return [getattr(self, f"idx_{s}") for s in range(self.n_shells)]

    def forward(self, u_prev: torch.Tensor, u_curr: torch.Tensor, nbr_mask=None) -> torch.Tensor:
        shells = self._shells()
        ks = F.softplus(self.raw_k)
        phys = torch.zeros_like(u_curr)
        for s_idx, idx in enumerate(shells):
            lap_u = (u_curr[:, idx] - u_curr.unsqueeze(-1)).sum(-1)
            phys = phys + ks[s_idx] * lap_u
        h = self.act(self.stem(torch.stack([u_prev, u_curr], -1)))
        for layer in self.layers:
            feats = [h]
            for idx in shells:
                feats.append((h[:, idx, :] - h.unsqueeze(2)).sum(2))
            h = h + self.act(layer(torch.cat(feats, -1)))
        return 2.0 * u_curr - u_prev + phys + self.head(h).squeeze(-1)


class StrictMultiShellDenoiseNet(nn.Module):
    """Unified strict [h, lap_s] denoiser (NO abs_mean, NO redundant mean)."""

    def __init__(self, shell_indices: List[np.ndarray], hidden_dim: int, n_layers: int = 3) -> None:
        super().__init__()
        self.n_shells = len(shell_indices)
        for s_idx, arr in enumerate(shell_indices):
            self.register_buffer(f"idx_{s_idx}", torch.from_numpy(arr).long())
        self.stem = nn.Linear(1, hidden_dim)
        self.layers = nn.ModuleList([nn.Linear((1 + self.n_shells) * hidden_dim, hidden_dim) for _ in range(n_layers)])
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)

    def _shells(self) -> List[torch.Tensor]:
        return [getattr(self, f"idx_{s}") for s in range(self.n_shells)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shells = self._shells()
        h = self.act(self.stem(x.unsqueeze(-1)))
        for layer in self.layers:
            feats = [h]
            for idx in shells:
                feats.append((h[:, idx, :] - h.unsqueeze(2)).sum(2))
            h = h + self.act(layer(torch.cat(feats, -1)))
        return x + self.head(h).squeeze(-1)


def sample_trilinear(vol: np.ndarray, coords: np.ndarray) -> np.ndarray:
    m = vol.shape[0]
    p = (coords % 1.0) * m
    i0 = np.floor(p).astype(np.int64) % m
    i1 = (i0 + 1) % m
    f = p - np.floor(p)
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    c000 = vol[i0[:, 0], i0[:, 1], i0[:, 2]]
    c100 = vol[i1[:, 0], i0[:, 1], i0[:, 2]]
    c010 = vol[i0[:, 0], i1[:, 1], i0[:, 2]]
    c110 = vol[i1[:, 0], i1[:, 1], i0[:, 2]]
    c001 = vol[i0[:, 0], i0[:, 1], i1[:, 2]]
    c101 = vol[i1[:, 0], i0[:, 1], i1[:, 2]]
    c011 = vol[i0[:, 0], i1[:, 1], i1[:, 2]]
    c111 = vol[i1[:, 0], i1[:, 1], i1[:, 2]]
    return (
        c000 * (1 - fx) * (1 - fy) * (1 - fz)
        + c100 * fx * (1 - fy) * (1 - fz)
        + c010 * (1 - fx) * fy * (1 - fz)
        + c110 * fx * fy * (1 - fz)
        + c001 * (1 - fx) * (1 - fy) * fz
        + c101 * fx * (1 - fy) * fz
        + c011 * (1 - fx) * fy * fz
        + c111 * fx * fy * fz
    ).astype(np.float32)


def make_clean_3d_fields(n_samples: int, fine_n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.0, 1.0, fine_n, endpoint=False, dtype=np.float32)
    X, Y, Z = np.meshgrid(grid, grid, grid, indexing="ij")
    vols = []
    for _ in range(n_samples):
        u = np.zeros_like(X)
        for _ in range(5):
            kx, ky, kz = rng.integers(-3, 4, size=3)
            if kx == 0 and ky == 0 and kz == 0:
                kx = 1
            amp = rng.uniform(0.3, 1.0)
            ph = rng.uniform(0, 2 * np.pi)
            u += amp * np.sin(2 * np.pi * (kx * X + ky * Y + kz * Z) + ph)
        u /= (np.std(u) + 1e-6)
        vols.append(u.astype(np.float32))
    return np.stack(vols, 0)


def train_denoiser(model: nn.Module, x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray, seed: int, device: str) -> float:
    torch.manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    xt = torch.from_numpy(x_tr).to(device)
    yt = torch.from_numpy(y_tr).to(device)
    xte = torch.from_numpy(x_te).to(device)
    yte = torch.from_numpy(y_te).to(device)
    for _ in range(45):
        model.train()
        perm = torch.randperm(xt.shape[0], device=device)
        for i in range(0, xt.shape[0], 16):
            idx = perm[i : i + 16]
            opt.zero_grad()
            loss = F.mse_loss(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(xte)
        return float(torch.sqrt(torch.mean((pred - yte) ** 2)) / (torch.sqrt(torch.mean(yte ** 2)) + 1e-8))


def summarize(vals: List[float]) -> Dict[str, object]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "median": float(np.median(a)),
        "q25": float(np.percentile(a, 25)),
        "q75": float(np.percentile(a, 75)),
        "n_div": int(np.sum(a > 2.0)),
        "n_gt_05": int(np.sum(a > 0.5)),
        "values": [round(float(x), 5) for x in a],
    }


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[R3-DECISIVE] Device={device} ({gpu})")

    out_dir = Path("results")
    r2_prev = json.loads((out_dir / "revisor_r2_final.json").read_text(encoding="utf-8"))

    # 1) DECISIVE CONTROL: Cubic-Sym6 (S=1, hidden=43, 11,397 params — EXACT parity with FCC-Sym12)
    print("[1/3] Running Cubic-Sym6 (S=1, C=43, 11,397 params) × 15 paired seeds on Medium...")
    fcc_m = FCCLattice(7, 1.0)
    cub_m = CubicLattice(11, 1.0)
    mi6, mi12, mi8 = _cubic_shells(cub_m.n_side)

    w_tr = generate_wave_dataset(fcc_m, cub_m, 64, 28, 24, seed=1001, substeps=8)
    w_va = generate_wave_dataset(fcc_m, cub_m, 64, 8, 24, seed=1002, substeps=8)
    w_te50 = generate_wave_dataset(fcc_m, cub_m, 64, 12, 54, seed=1003, substeps=8)
    cub_tr = w_tr["cubic"].reshape(28, 24, -1)
    cub_va = w_va["cubic"].reshape(8, 24, -1)
    cub_te50 = w_te50["cubic"].reshape(12, 54, -1)

    hd_c6, pr_c6 = find_best_hidden_dim(lambda d: StrictMultiShellWaveNet([mi6], hidden_dim=d), target_params=11500, min_dim=4, max_dim=64)
    print(f"  [Config] Cubic-Sym6: hidden={hd_c6}, params={pr_c6} (FCC-Sym12: hidden={r2_prev['configs']['FCC-Sym12']['hidden']}, params={r2_prev['configs']['FCC-Sym12']['params']})")

    c6_m = {"e1": [], "e20": [], "e50": [], "k_vals": []}
    for s in range(15):
        m, _ = train_model_rollout(StrictMultiShellWaveNet([mi6], hidden_dim=hd_c6), cub_tr, cub_va, horizon=2, stride=2, epochs=40, batch_size=32, lr=3e-3, weight_decay=1e-4, seed=s, device=device)
        c6_m["e1"].append(float(eval_one_step(m, cub_te50[:, :24], device=device)["nrmse_1"]))
        c6_m["e20"].append(float(eval_rollout(m, cub_te50, rollout_steps=20, device=device)["nrmse_rollout_mean"]))
        c6_m["e50"].append(float(eval_rollout(m, cub_te50, rollout_steps=50, device=device)["nrmse_rollout_mean"]))
        c6_m["k_vals"].append([round(float(x), 4) for x in F.softplus(m.raw_k).detach().cpu().tolist()])

    # Also log learned k_s for FCC-Sym12, FCC-Sym18, Cubic-Sym27 on 3 representative seeds (0, 1, 2) for CFL analysis
    print("[1b/3] Auditing learned k_s & CFL spectral bound on Medium (seeds 0..2)...")
    cfl_audit = {}
    shell_defs = {
        "Cubic-Sym6": ("cubic", [mi6], [6], hd_c6),
        "FCC-Sym12": ("fcc", [fcc_m.nn1_idx], [12], r2_prev["configs"]["FCC-Sym12"]["hidden"]),
        "FCC-Sym18": ("fcc", [fcc_m.nn1_idx, fcc_m.nn2_idx], [12, 6], r2_prev["configs"]["FCC-Sym18"]["hidden"]),
        "Cubic-Sym27": ("cubic", [mi6, mi12, mi8], [6, 12, 8], r2_prev["configs"]["Cubic-Sym27"]["hidden"]),
    }
    for name, (lat, sh, degs, hd) in shell_defs.items():
        if name == "Cubic-Sym6":
            ks_list = c6_m["k_vals"]
        else:
            ks_list = []
            tr_d, va_d = (cub_tr, cub_va) if lat == "cubic" else (w_tr["fcc"], w_va["fcc"])
            for s in range(3):
                m, _ = train_model_rollout(StrictMultiShellWaveNet(sh, hidden_dim=hd), tr_d, va_d, horizon=2, stride=2, epochs=40, batch_size=32, lr=3e-3, weight_decay=1e-4, seed=s, device=device)
                ks_list.append([round(float(x), 4) for x in F.softplus(m.raw_k).detach().cpu().tolist()])
        # Worst-case Gershgorin upper bound on -lap eigenvalue is 2 * sum(deg_s * k_s); leapfrog requires <= 4 => sum(deg_s*k_s) <= 2
        cfl_vals = [float(sum(d * k for d, k in zip(degs, ks))) for ks in ks_list]
        cfl_audit[name] = {
            "degrees": degs,
            "learned_k_samples": ks_list[:5],
            "mean_sum_deg_k": round(float(np.mean(cfl_vals)), 4),
            "max_sum_deg_k": round(float(np.max(cfl_vals)), 4),
        }
        print(f"  [CFL] {name:12s}: mean(sum deg*k)={cfl_audit[name]['mean_sum_deg_k']:.4f} (limit<=2.0) | k[0]={ks_list[0]}")

    # Paired tests: FCC-Sym12 vs Cubic-Sym6, Cubic-Sym6 vs Cubic-Sym27, Cubic-Sym6 vs FCC-Sym18
    stat_r3 = {}
    for metric in ("e20", "e50"):
        v_c6 = np.asarray(c6_m[metric], dtype=np.float64)
        for other in ("FCC-Sym12", "FCC-Sym18", "Cubic-Sym27"):
            v_o = np.asarray(r2_prev["medium_15seeds"][other][metric]["values"], dtype=np.float64)
            _, p_welch = stats.ttest_ind(v_o, v_c6, equal_var=False)
            _, p_wilcox = stats.wilcoxon(v_o, v_c6)
            wins_other = int(np.sum(v_o < v_c6))
            stat_r3[f"{metric}:{other}_vs_Cubic-Sym6"] = {
                "p_welch": float(p_welch),
                "p_wilcoxon_paired": float(p_wilcox),
                f"wins_{other}": wins_other,
            }

    # 2) Cubic-Sym6 on LARGE (4,096 nodes, 5 seeds)
    print("[2/3] Running Cubic-Sym6 on Large (4,096 nodes, 5 seeds)...")
    fcc_l = FCCLattice(10, 1.0)
    cub_l = CubicLattice(16, 1.0)
    li6, li12, li8 = _cubic_shells(cub_l.n_side)
    wl_tr = generate_wave_dataset(fcc_l, cub_l, 64, 28, 24, seed=1001, substeps=8)
    wl_va = generate_wave_dataset(fcc_l, cub_l, 64, 8, 24, seed=1002, substeps=8)
    wl_te = generate_wave_dataset(fcc_l, cub_l, 64, 10, 54, seed=1003, substeps=8)
    cubl_tr = wl_tr["cubic"].reshape(28, 24, -1)
    cubl_va = wl_va["cubic"].reshape(8, 24, -1)
    cubl_te = wl_te["cubic"].reshape(10, 54, -1)
    c6_l = {"e20": [], "e50": []}
    for s in range(5):
        m, _ = train_model_rollout(StrictMultiShellWaveNet([li6], hidden_dim=hd_c6), cubl_tr, cubl_va, horizon=2, stride=2, epochs=40, batch_size=32, lr=3e-3, weight_decay=1e-4, seed=s, device=device)
        c6_l["e20"].append(float(eval_rollout(m, cubl_te, rollout_steps=20, device=device)["nrmse_rollout_mean"]))
        c6_l["e50"].append(float(eval_rollout(m, cubl_te, rollout_steps=50, device=device)["nrmse_rollout_mean"]))

    # 3) STRICT [h, lap_s] Post-Sampling 3D Denoising (5 seeds, ~4,000 nodes — ZERO abs_mean)
    print("[3/3] Re-running Post-Sampling 3D Denoising with STRICT [h, lap_s] descriptors (5 seeds)...")
    bcc_coords, bcc_nbrs = _build_bcc_lattice(13)  # 4,394 nodes
    cub_coords = np.stack(np.meshgrid(np.linspace(0, 1, 16, endpoint=False), np.linspace(0, 1, 16, endpoint=False), np.linspace(0, 1, 16, endpoint=False), indexing="ij"), -1).reshape(-1, 3).astype(np.float32)

    vols_tr = make_clean_3d_fields(80, 64, seed=5001)
    vols_te = make_clean_3d_fields(24, 64, seed=5002)

    lat_specs = {
        "Cubic-Sym6": (cub_coords, [li6]),
        "Cubic-Edge12": (cub_coords, [li12]),
        "Cubic-Sym27": (cub_coords, [li6, li12, li8]),
        "BCC-Sym8": (bcc_coords, [bcc_nbrs]),
        "FCC-Sym12": (fcc_l.coords, [fcc_l.nn1_idx]),
        "FCC-Sym18": (fcc_l.coords, [fcc_l.nn1_idx, fcc_l.nn2_idx]),
    }
    strict_denoise = {}
    for name, (coords, shells) in lat_specs.items():
        y_tr = np.stack([sample_trilinear(v, coords) for v in vols_tr], 0)
        y_te = np.stack([sample_trilinear(v, coords) for v in vols_te], 0)
        rng_tr = np.random.default_rng(7001)
        rng_te = np.random.default_rng(7002)
        x_tr = (y_tr + 0.275 * rng_tr.standard_normal(y_tr.shape)).astype(np.float32)
        x_te = (y_te + 0.275 * rng_te.standard_normal(y_te.shape)).astype(np.float32)
        raw_nrmse = float(np.sqrt(np.mean((x_te - y_te) ** 2)) / (np.sqrt(np.mean(y_te ** 2)) + 1e-8))
        hd, pr = find_best_hidden_dim(lambda d: StrictMultiShellDenoiseNet(shells, hidden_dim=d), target_params=11500, min_dim=4, max_dim=64)
        errs = [train_denoiser(StrictMultiShellDenoiseNet(shells, hidden_dim=hd), x_tr, y_tr, x_te, y_te, seed=s, device=device) for s in range(5)]
        strict_denoise[name] = {
            "nodes": int(coords.shape[0]),
            "hidden": hd,
            "params": pr,
            "raw_nrmse": round(raw_nrmse, 4),
            "mean": float(np.mean(errs)),
            "std": float(np.std(errs, ddof=1)),
        }
        print(f"  [Strict Denoise] {name:12s} (C={hd:2d}, {pr:5d}p): NRMSE={np.mean(errs):.4f} ± {np.std(errs, ddof=1):.4f}")

    payload = {
        "gpu": gpu,
        "cubic_sym6_config": {"hidden": hd_c6, "params": pr_c6},
        "cubic_sym6_medium_15seeds": {k: summarize(v) for k, v in c6_m.items() if k != "k_vals"},
        "cubic_sym6_large_5seeds": {k: summarize(v) for k, v in c6_l.items()},
        "stat_tests_vs_cubic_sym6": stat_r3,
        "cfl_audit_medium": cfl_audit,
        "strict_post_noise_denoise": strict_denoise,
        "seconds": time.perf_counter() - t0,
    }
    (out_dir / "revisor_r3_decisive.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    s20, s50 = payload["cubic_sym6_medium_15seeds"]["e20"], payload["cubic_sym6_medium_15seeds"]["e50"]
    print(f"\n[DECISIVE RESULT] Cubic-Sym6 Medium (15 seeds): 20p med={s20['median']:.4f} (mean={s20['mean']:.4f}±{s20['std']:.4f}) | 50p med={s50['median']:.4f} | div={s50['n_div']}/15")
    for k, v in stat_r3.items():
        print(f"  {k}: p_wilcoxon={v['p_wilcoxon_paired']:.5f}, p_welch={v['p_welch']:.5f}")
    print(f"[R3-DECISIVE] DONE in {time.perf_counter()-t0:.1f}s -> results/revisor_r3_decisive.json")


if __name__ == "__main__":
    main()
