"""Reviewer R2 Definitive Experiment (GPU, 15 paired seeds, strict descriptor parity).

Resolves ALL R2 blockers:
1. 15 paired seeds (0..14): mean±std, median [IQR], per-seed list, divergences, Welch & Wilcoxon p-values.
2. Strictly equivalent descriptors (NO abs_mean, NO redundant lap+mean):
   - Cubic-Sym27 (cons): [h, lap6, lap12, lap8] -> 4C -> C
   - FCC-Sym12   (cons): [h, lap12]             -> 2C -> C  (NOW with conservative backbone!)
   - FCC-Sym18   (cons): [h, lap12, lap6]       -> 3C -> C
3. Classical no-network FDTD/Verlet integrator baselines on BOTH Cubic and FCC grids.
4. Both 20-step AND 50-step autoregressive rollouts (T=54 frames from fine 64^3 4th-order FDTD).
5. Large-scale (4000/4096) 5-seed check of conservative FCC-Sym12 vs FCC-Sym18 vs Cubic-Sym27.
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


class StrictMultiShellWaveNet(nn.Module):
    """Unified, strictly equivalent Oh-symmetric conservative wave network.

    Descriptors per layer are ONLY [h, lap_shell_1, ..., lap_shell_S] (zero abs_mean, zero mean/lap redundancy).
    Conservative backbone uses learnable positive couplings softplus(raw_k_s) for each shell.
    """

    def __init__(self, shell_indices: List[np.ndarray], hidden_dim: int, n_layers: int = 3) -> None:
        super().__init__()
        self.n_shells = len(shell_indices)
        for s_idx, arr in enumerate(shell_indices):
            self.register_buffer(f"idx_{s_idx}", torch.from_numpy(arr).long())
        # Initialize all shell couplings gently and identically across architectures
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


def classical_verlet_rollout(traj: np.ndarray, idx: np.ndarray, k_eff: float, steps: int) -> Dict[str, float]:
    """Pure classical no-network leapfrog integrator u_{t+1} = 2 u_t - u_{t-1} + k_eff * lap(u_t)."""
    u_p = traj[:, 0].astype(np.float64, copy=True)
    u_c = traj[:, 1].astype(np.float64, copy=True)
    errs = []
    for k in range(steps):
        lap = np.sum(u_c[:, idx] - u_c[:, :, None], axis=2)
        u_n = 2.0 * u_c - u_p + k_eff * lap
        tgt = traj[:, 2 + k].astype(np.float64)
        e = float(np.sqrt(np.mean((u_n - tgt) ** 2)) / (np.sqrt(np.mean(tgt ** 2)) + 1e-8))
        errs.append(e if np.isfinite(e) else 1e6)
        u_p, u_c = u_c, u_n
    return {"mean_20": float(np.mean(errs[:20])), "mean_50": float(np.mean(errs[:steps])), "step_50": float(errs[-1])}


def calibrate_classical_k(val_traj: np.ndarray, idx: np.ndarray) -> float:
    """Fit optimal scalar k_eff on validation 1-step pairs (exact linear least squares)."""
    u_p = val_traj[:, :-2].astype(np.float64)
    u_c = val_traj[:, 1:-1].astype(np.float64)
    u_n = val_traj[:, 2:].astype(np.float64)
    y = u_n - 2.0 * u_c + u_p
    lap = np.sum(u_c[:, :, idx] - u_c[:, :, :, None], axis=3)
    return float(np.sum(y * lap) / (np.sum(lap * lap) + 1e-12))


def summarize(vals: List[float]) -> Dict[str, object]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "median": float(np.median(a)),
        "q25": float(np.percentile(a, 25)),
        "q75": float(np.percentile(a, 75)),
        "n_div": int(np.sum(a > 2.0)),
        "values": [round(float(x), 5) for x in a],
    }


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[R2-FINAL] Device={device} ({gpu})")

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) MEDIUM (FCC=1372 vs Cubic=1331, fine=64^3, T=54 frames for 50-step rollouts, 15 paired seeds!)
    fcc_m = FCCLattice(7, 1.0)
    cub_m = CubicLattice(11, 1.0)
    mi6, mi12, mi8 = _cubic_shells(cub_m.n_side)

    print("[1/3] Generating medium T=54 wave trajectories from common 64^3 4th-order FDTD...")
    w_tr = generate_wave_dataset(fcc_m, cub_m, 64, 28, 24, seed=1001, substeps=8)
    w_va = generate_wave_dataset(fcc_m, cub_m, 64, 8, 24, seed=1002, substeps=8)
    w_te50 = generate_wave_dataset(fcc_m, cub_m, 64, 12, 54, seed=1003, substeps=8)

    cub_tr = w_tr["cubic"].reshape(28, 24, -1)
    cub_va = w_va["cubic"].reshape(8, 24, -1)
    cub_te50 = w_te50["cubic"].reshape(12, 54, -1)

    # No-network classical integrators calibrated on validation set
    k_cub6 = calibrate_classical_k(cub_va, mi6)
    k_fcc12 = calibrate_classical_k(w_va["fcc"], fcc_m.nn1_idx)
    cl_cub6 = classical_verlet_rollout(cub_te50, mi6, k_cub6, steps=50)
    cl_fcc12 = classical_verlet_rollout(w_te50["fcc"], fcc_m.nn1_idx, k_fcc12, steps=50)
    print(f"  [No-Net] Cubic-6 FDTD  (k={k_cub6:.4f}): 20p={cl_cub6['mean_20']:.4f} | 50p={cl_cub6['mean_50']:.4f}")
    print(f"  [No-Net] FCC-12 Verlet (k={k_fcc12:.4f}): 20p={cl_fcc12['mean_20']:.4f} | 50p={cl_fcc12['mean_50']:.4f}")

    # Strictly equivalent neural models (~11,500 params)
    builders_m = {
        "Cubic-Sym27": ("cubic", lambda d: StrictMultiShellWaveNet([mi6, mi12, mi8], hidden_dim=d)),
        "FCC-Sym12": ("fcc", lambda d: StrictMultiShellWaveNet([fcc_m.nn1_idx], hidden_dim=d)),
        "FCC-Sym18": ("fcc", lambda d: StrictMultiShellWaveNet([fcc_m.nn1_idx, fcc_m.nn2_idx], hidden_dim=d)),
    }
    cfgs_m = {}
    for k, (_, fn) in builders_m.items():
        hd, pr = find_best_hidden_dim(fn, target_params=11500, min_dim=4, max_dim=64)
        cfgs_m[k] = {"hidden": hd, "params": pr}
        print(f"  [Config] {k:12s}: hidden={hd:2d}, params={pr}")

    seeds15 = list(range(15))
    res_m: Dict[str, Dict[str, List[float]]] = {k: {"e1": [], "e20": [], "e50": [], "k_vals": []} for k in builders_m}

    print("[2/3] Training 3 strictly equivalent models × 15 paired seeds on medium...")
    for s in seeds15:
        for k, (lat, fn) in builders_m.items():
            tr_d, va_d, te_d = (cub_tr, cub_va, cub_te50) if lat == "cubic" else (w_tr["fcc"], w_va["fcc"], w_te50["fcc"])
            m, _ = train_model_rollout(fn(cfgs_m[k]["hidden"]), tr_d, va_d, horizon=2, stride=2, epochs=40, batch_size=32, lr=3e-3, weight_decay=1e-4, seed=s, device=device)
            e1 = eval_one_step(m, te_d[:, :24], device=device)["nrmse_1"]
            r20 = eval_rollout(m, te_d, rollout_steps=20, device=device)["nrmse_rollout_mean"]
            r50 = eval_rollout(m, te_d, rollout_steps=50, device=device)["nrmse_rollout_mean"]
            res_m[k]["e1"].append(float(e1))
            res_m[k]["e20"].append(float(r20))
            res_m[k]["e50"].append(float(r50))
            res_m[k]["k_vals"].append([round(float(x), 4) for x in F.softplus(m.raw_k).detach().cpu().tolist()])
        if (s + 1) % 5 == 0:
            print(f"  completed {s+1}/15 seeds (elapsed={time.perf_counter()-t0:.1f}s)")

    # Exact paired statistical tests (Wilcoxon signed-rank + Welch t-test)
    stat_tests = {}
    for metric in ("e20", "e50"):
        for a, b in [("FCC-Sym18", "Cubic-Sym27"), ("FCC-Sym12", "Cubic-Sym27"), ("FCC-Sym18", "FCC-Sym12")]:
            va_l, vb_l = np.asarray(res_m[a][metric]), np.asarray(res_m[b][metric])
            _, p_welch = stats.ttest_ind(va_l, vb_l, equal_var=False)
            _, p_wilcox = stats.wilcoxon(va_l, vb_l)
            stat_tests[f"{metric}:{a}_vs_{b}"] = {"p_welch": float(p_welch), "p_wilcoxon_paired": float(p_wilcox)}

    # 3) LARGE (4000 vs 4096) 5-seed check WITH conservative FCC-Sym12 (fixing earlier bug!)
    print("\n[3/3] Large (4000/4096) 5-seed check with conservative FCC-Sym12 vs FCC-Sym18 vs Cubic-Sym27...")
    fcc_l = FCCLattice(10, 1.0)
    cub_l = CubicLattice(16, 1.0)
    li6, li12, li8 = _cubic_shells(cub_l.n_side)
    wl_tr = generate_wave_dataset(fcc_l, cub_l, 64, 28, 24, seed=1001, substeps=8)
    wl_va = generate_wave_dataset(fcc_l, cub_l, 64, 8, 24, seed=1002, substeps=8)
    wl_te = generate_wave_dataset(fcc_l, cub_l, 64, 10, 54, seed=1003, substeps=8)
    cubl_tr = wl_tr["cubic"].reshape(28, 24, -1)
    cubl_va = wl_va["cubic"].reshape(8, 24, -1)
    cubl_te = wl_te["cubic"].reshape(10, 54, -1)

    kl_cub6 = calibrate_classical_k(cubl_va, li6)
    kl_fcc12 = calibrate_classical_k(wl_va["fcc"], fcc_l.nn1_idx)
    cll_cub6 = classical_verlet_rollout(cubl_te, li6, kl_cub6, steps=50)
    cll_fcc12 = classical_verlet_rollout(wl_te["fcc"], fcc_l.nn1_idx, kl_fcc12, steps=50)
    print(f"  [No-Net Large] Cubic-6 FDTD : 20p={cll_cub6['mean_20']:.4f} | 50p={cll_cub6['mean_50']:.4f}")
    print(f"  [No-Net Large] FCC-12 Verlet: 20p={cll_fcc12['mean_20']:.4f} | 50p={cll_fcc12['mean_50']:.4f}")

    builders_l = {
        "Cubic-Sym27": ("cubic", lambda d: StrictMultiShellWaveNet([li6, li12, li8], hidden_dim=d)),
        "FCC-Sym12": ("fcc", lambda d: StrictMultiShellWaveNet([fcc_l.nn1_idx], hidden_dim=d)),
        "FCC-Sym18": ("fcc", lambda d: StrictMultiShellWaveNet([fcc_l.nn1_idx, fcc_l.nn2_idx], hidden_dim=d)),
    }
    res_l: Dict[str, Dict[str, List[float]]] = {k: {"e20": [], "e50": []} for k in builders_l}
    for s in range(5):
        for k, (lat, fn) in builders_l.items():
            tr_d, va_d, te_d = (cubl_tr, cubl_va, cubl_te) if lat == "cubic" else (wl_tr["fcc"], wl_va["fcc"], wl_te["fcc"])
            m, _ = train_model_rollout(fn(cfgs_m[k]["hidden"]), tr_d, va_d, horizon=2, stride=2, epochs=40, batch_size=32, lr=3e-3, weight_decay=1e-4, seed=s, device=device)
            res_l[k]["e20"].append(float(eval_rollout(m, te_d, rollout_steps=20, device=device)["nrmse_rollout_mean"]))
            res_l[k]["e50"].append(float(eval_rollout(m, te_d, rollout_steps=50, device=device)["nrmse_rollout_mean"]))

    summary_m = {k: {m: summarize(v) for m, v in d.items() if m != "k_vals"} for k, d in res_m.items()}
    summary_l = {k: {m: summarize(v) for m, v in d.items()} for k, d in res_l.items()}

    payload = {
        "gpu": gpu,
        "configs": cfgs_m,
        "no_net_medium": {"cubic6": cl_cub6, "fcc12": cl_fcc12},
        "no_net_large": {"cubic6": cll_cub6, "fcc12": cll_fcc12},
        "medium_15seeds": summary_m,
        "large_5seeds": summary_l,
        "stat_tests_medium": stat_tests,
        "seconds": time.perf_counter() - t0,
    }
    (out_dir / "revisor_r2_final.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        f"# Resultados Definitivos R2 (15 Semillas Pareadas, Descriptores Estrictos, 50 Pasos) — {gpu}",
        "",
        "## 1. Integradores Clásicos SIN Red (Mismo Campo Continuo `64³`)",
        f"- **Medium (`1,331` / `1,372`):** Cubic-6 FDTD → `20p = {cl_cub6['mean_20']:.4f}`, `50p = {cl_cub6['mean_50']:.4f}` | FCC-12 Verlet → `20p = {cl_fcc12['mean_20']:.4f}`, `50p = {cl_fcc12['mean_50']:.4f}`",
        f"- **Large (`4,096` / `4,000`):** Cubic-6 FDTD → `20p = {cll_cub6['mean_20']:.4f}`, `50p = {cll_cub6['mean_50']:.4f}` | FCC-12 Verlet → `20p = {cll_fcc12['mean_20']:.4f}`, `50p = {cll_fcc12['mean_50']:.4f}`",
        "",
        "## 2. Medium (`1,372` vs `1,331`, 15 Semillas Pareadas — Descriptores Estrictos `[h, lap_s]`)",
        "",
        "| Modelo | Hidden / Params | 20p Media ± Std | 20p Mediana [IQR] | 50p Mediana [IQR] | Div (>2.0) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in ["Cubic-Sym27", "FCC-Sym12", "FCC-Sym18"]:
        s20, s50 = summary_m[k]["e20"], summary_m[k]["e50"]
        lines.append(
            f"| `{k}` | `{cfgs_m[k]['hidden']}` / `{cfgs_m[k]['params']}` | "
            f"`{s20['mean']:.4f} ± {s20['std']:.4f}` | `{s20['median']:.4f} [{s20['q25']:.4f}–{s20['q75']:.4f}]` | "
            f"`{s50['median']:.4f} [{s50['q25']:.4f}–{s50['q75']:.4f}]` | `{s50['n_div']}/15` |"
        )

    lines += ["", "### Tests Estadísticos Pareados (Medium, 15 semillas)", ""]
    for name, st in stat_tests.items():
        lines.append(f"- **`{name}`:** Wilcoxon pareado `p = {st['p_wilcoxon_paired']:.5f}` | Welch `p = {st['p_welch']:.5f}`")

    lines += [
        "",
        "## 3. Large (`4,000` vs `4,096`, 5 Semillas — `FCC-Sym12` YA con esqueleto conservativo)",
        "",
        "| Modelo | 20p Media ± Std | 20p Mediana [IQR] | 50p Mediana [IQR] | Div (>2.0) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for k in ["Cubic-Sym27", "FCC-Sym12", "FCC-Sym18"]:
        s20, s50 = summary_l[k]["e20"], summary_l[k]["e50"]
        lines.append(
            f"| `{k}` | `{s20['mean']:.4f} ± {s20['std']:.4f}` | "
            f"`{s20['median']:.4f} [{s20['q25']:.4f}–{s20['q75']:.4f}]` | "
            f"`{s50['median']:.4f} [{s50['q25']:.4f}–{s50['q75']:.4f}]` | `{s50['n_div']}/5` |"
        )

    (out_dir / "informe_revisor_r2_final.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[R2-FINAL] DONE in {time.perf_counter()-t0:.1f}s -> results/informe_revisor_r2_final.md")


if __name__ == "__main__":
    main()
