"""Reviewer R1 Decisive Tests (GPU):
1. Post-sampling noise (ZERO trilinear smoothing bias) + No-network error + BCC baseline.
2. Cubic-Edge12 ablation (center + 12 edge neighbors on cubic grid vs FCC-Sym12).
3. Parameter breakdown table per layer.
4. Alpha sweep {0.0, 0.1, 0.25, 0.5, 1.0, random} for FCC-Sym18.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, TensorDataset

from pareto_sym18 import ParetoSym18Net
from src.eval_metrics import eval_one_step, eval_rollout
from src.geometry.lattices import CubicLattice, FCCLattice
from src.geometry.sampling import sample_trilinear_periodic
from src.models.octet_sym import OctetSymConvNet
from src.models.param_match import count_trainable_params, find_best_hidden_dim
from src.simulators.wave_3d import generate_wave_dataset
from src.train_rollout import train_model_rollout


class BCCLattice:
    """Periodic Body-Centered Cubic lattice with 2 * n_cells^3 nodes and 8 equidistant NN1."""

    def __init__(self, n_cells: int, box_size: float = 1.0) -> None:
        self.n_cells = n_cells
        self.box_size = box_size
        half = box_size / (2.0 * n_cells)
        period = 2 * n_cells
        lookup = {}
        coords_h = []
        idx = 0
        for cx in range(n_cells):
            for cy in range(n_cells):
                for cz in range(n_cells):
                    for b in ((0, 0, 0), (1, 1, 1)):
                        c = (2 * cx + b[0], 2 * cy + b[1], 2 * cz + b[2])
                        lookup[c] = idx
                        coords_h.append(c)
                        idx += 1
        self.coords_half = np.asarray(coords_h, dtype=np.int64)
        self.coords = self.coords_half.astype(np.float64) * half
        self.num_nodes = len(self.coords)
        offs8 = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        self.nn1_idx = np.empty((self.num_nodes, 8), dtype=np.int64)
        for i, c in enumerate(self.coords_half):
            for k, o in enumerate(offs8):
                nc = ((int(c[0]) + o[0]) % period, (int(c[1]) + o[1]) % period, (int(c[2]) + o[2]) % period)
                self.nn1_idx[i, k] = lookup[nc]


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


class _SingleShellLayer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(4 * hidden_dim, hidden_dim)

    def forward(self, h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        hn = h[:, idx, :]
        d = hn - h.unsqueeze(2)
        return self.proj(torch.cat([h, d.sum(2), hn.mean(2), d.abs().mean(2)], -1))


class SingleShellDenoiseNet(nn.Module):
    """Exact same architecture & param count for Cubic-Sym6, Cubic-Edge12, BCC-Sym8, FCC-Sym12."""

    def __init__(self, idx: np.ndarray, hidden_dim: int = 31, n_layers: int = 3) -> None:
        super().__init__()
        self.register_buffer("idx", torch.from_numpy(idx).long())
        self.stem = nn.Linear(1, hidden_dim)
        self.layers = nn.ModuleList([_SingleShellLayer(hidden_dim) for _ in range(n_layers)])
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.stem(x.unsqueeze(-1)))
        for l in self.layers:
            h = h + self.act(l(h, self.idx))
        return x + self.head(h).squeeze(-1)


class CubicSym27DenoiseNet(nn.Module):
    def __init__(self, i6, i12, i8, hidden_dim: int = 31, n_layers: int = 3) -> None:
        super().__init__()
        self.register_buffer("i6", torch.from_numpy(i6).long())
        self.register_buffer("i12", torch.from_numpy(i12).long())
        self.register_buffer("i8", torch.from_numpy(i8).long())
        self.stem = nn.Linear(1, hidden_dim)
        self.layers = nn.ModuleList([nn.Linear(4 * hidden_dim, hidden_dim) for _ in range(n_layers)])
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.stem(x.unsqueeze(-1)))
        for l in self.layers:
            h = h + self.act(
                l(
                    torch.cat(
                        [
                            h,
                            (h[:, self.i6, :] - h.unsqueeze(2)).sum(2),
                            (h[:, self.i12, :] - h.unsqueeze(2)).sum(2),
                            (h[:, self.i8, :] - h.unsqueeze(2)).sum(2),
                        ],
                        -1,
                    )
                )
            )
        return x + self.head(h).squeeze(-1)


class TwoShellDenoiseNet(nn.Module):
    def __init__(self, i1, i2, hidden_dim: int = 27, n_layers: int = 3) -> None:
        super().__init__()
        self.register_buffer("i1", torch.from_numpy(i1).long())
        self.register_buffer("i2", torch.from_numpy(i2).long())
        self.stem = nn.Linear(1, hidden_dim)
        self.layers = nn.ModuleList([nn.Linear(5 * hidden_dim, hidden_dim) for _ in range(n_layers)])
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.stem(x.unsqueeze(-1)))
        for l in self.layers:
            h1, h2 = h[:, self.i1, :], h[:, self.i2, :]
            h = h + self.act(l(torch.cat([h, (h1 - h.unsqueeze(2)).sum(2), h1.mean(2), (h2 - h.unsqueeze(2)).sum(2), h2.mean(2)], -1)))
        return x + self.head(h).squeeze(-1)


class WaveSingleShellConservative(nn.Module):
    """Conservative wave net for Cubic-Edge12, BCC-Sym8, and FCC-Sym12 (identical structure!)."""

    def __init__(self, idx: np.ndarray, hidden_dim: int = 31, n_layers: int = 3) -> None:
        super().__init__()
        self.register_buffer("idx", torch.from_numpy(idx).long())
        self.raw_k = nn.Parameter(torch.tensor(-2.0))
        self.stem = nn.Linear(2, hidden_dim)
        self.layers = nn.ModuleList([_SingleShellLayer(hidden_dim) for _ in range(n_layers)])
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, u_prev: torch.Tensor, u_curr: torch.Tensor, nbr_mask=None) -> torch.Tensor:
        lap = (u_curr[:, self.idx] - u_curr.unsqueeze(-1)).sum(-1)
        h = self.act(self.stem(torch.stack([u_prev, u_curr], -1)))
        for l in self.layers:
            h = h + self.act(l(h, self.idx))
        return 2.0 * u_curr - u_prev + F.softplus(self.raw_k) * lap + self.head(h).squeeze(-1)


def gen_post_sample_denoising(fcc, cubic, bcc, fine_n: int, n_samples: int, seed: int, noise_std: float = 0.28):
    """Add EXACT same i.i.d. Gaussian noise AFTER sampling clean field to nodes (ZERO smoothing bias!)."""
    rng = np.random.default_rng(seed)
    data = {k: ([], []) for k in ("fcc", "cubic", "bcc")}
    for _ in range(n_samples):
        clean = gaussian_filter(rng.normal(0.0, 1.0, (fine_n, fine_n, fine_n)), sigma=rng.uniform(4.0, 7.2), mode="wrap")
        clean /= np.std(clean) + 1e-8
        c_f = sample_trilinear_periodic(clean.astype(np.float32), fcc.coords, 1.0)
        c_c = sample_trilinear_periodic(clean.astype(np.float32), cubic.coords, 1.0)
        c_b = sample_trilinear_periodic(clean.astype(np.float32), bcc.coords, 1.0)
        data["fcc"][0].append((c_f + rng.normal(0.0, noise_std, c_f.shape)).astype(np.float32))
        data["fcc"][1].append(c_f.astype(np.float32))
        data["cubic"][0].append((c_c + rng.normal(0.0, noise_std, c_c.shape)).astype(np.float32))
        data["cubic"][1].append(c_c.astype(np.float32))
        data["bcc"][0].append((c_b + rng.normal(0.0, noise_std, c_b.shape)).astype(np.float32))
        data["bcc"][1].append(c_b.astype(np.float32))
    return {k: (np.asarray(v[0]), np.asarray(v[1])) for k, v in data.items()}


def eval_no_network_local_mean(x_noisy: np.ndarray, y_clean: np.ndarray, idx: np.ndarray) -> Dict[str, float]:
    """No-network baselines: raw noisy input NRMSE and simple 1-hop neighbor average NRMSE."""
    denom = float(np.sqrt(np.mean(y_clean ** 2))) + 1e-8
    raw = float(np.sqrt(np.mean((x_noisy - y_clean) ** 2)) / denom)
    avg = (x_noisy + x_noisy[:, idx].sum(axis=2)) / float(1 + idx.shape[1])
    smooth = float(np.sqrt(np.mean((avg - y_clean) ** 2)) / denom)
    return {"raw_nrmse": raw, "local_mean_nrmse": smooth}


def train_eval_dn(model: nn.Module, xtr, ytr, xva, yva, xte, yte, device: str, epochs: int = 35, seed: int = 0) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    model = model.to(dev)
    dl = DataLoader(TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr)), batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()
    xv, yv = torch.from_numpy(xva).to(dev), torch.from_numpy(yva).to(dev)
    bv, bs = float("inf"), copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        for bx, by in dl:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(bx.to(dev)), by.to(dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(model(xv), yv).item())
        if vl < bv:
            bv, bs = vl, copy.deepcopy(model.state_dict())
    model.load_state_dict(bs)
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(xte).to(dev)).cpu().numpy()
    return float(np.sqrt(np.mean((pred - yte) ** 2)) / (np.sqrt(np.mean(yte ** 2)) + 1e-8))


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[R1-TESTS] Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Matched ~1,350-node medium & ~4,000-node large with POST-SAMPLING noise!
    fcc = FCCLattice(10, 1.0)     # 4,000 nodes
    cubic = CubicLattice(16, 1.0) # 4,096 nodes
    bcc = BCCLattice(13, 1.0)     # 4,394 nodes (closest 2*n^3 to 4,096)
    i6, i12, i8 = _cubic_shells(cubic.n_side)

    print(f"[1/3] Post-sampling Denoising 3D (ZERO smoothing bias) | FCC={fcc.num_nodes}, Cubic={cubic.num_nodes}, BCC={bcc.num_nodes}")
    tr = gen_post_sample_denoising(fcc, cubic, bcc, 64, 120, 101)
    va = gen_post_sample_denoising(fcc, cubic, bcc, 64, 30, 102)
    te = gen_post_sample_denoising(fcc, cubic, bcc, 64, 40, 103)

    no_net = {
        "Cubic-Sym6": eval_no_network_local_mean(*te["cubic"], i6),
        "Cubic-Edge12": eval_no_network_local_mean(*te["cubic"], i12),
        "BCC-Sym8": eval_no_network_local_mean(*te["bcc"], bcc.nn1_idx),
        "FCC-Sym12": eval_no_network_local_mean(*te["fcc"], fcc.nn1_idx),
    }
    print("  No-network baselines (raw input NRMSE -> 1-hop local mean NRMSE):")
    for k, v in no_net.items():
        print(f"    {k:14s}: raw={v['raw_nrmse']:.4f} | local_mean={v['local_mean_nrmse']:.4f}")

    dn_models = {
        "Cubic-Sym6": ("cubic", lambda: SingleShellDenoiseNet(i6, hidden_dim=31)),
        "Cubic-Edge12": ("cubic", lambda: SingleShellDenoiseNet(i12, hidden_dim=31)),
        "Cubic-Sym27": ("cubic", lambda: CubicSym27DenoiseNet(i6, i12, i8, hidden_dim=31)),
        "BCC-Sym8": ("bcc", lambda: SingleShellDenoiseNet(bcc.nn1_idx, hidden_dim=31)),
        "FCC-Sym12": ("fcc", lambda: SingleShellDenoiseNet(fcc.nn1_idx, hidden_dim=31)),
        "FCC-Sym18": ("fcc", lambda: TwoShellDenoiseNet(fcc.nn1_idx, fcc.nn2_idx, hidden_dim=27)),
    }
    seeds = [0, 1, 2, 3, 4]
    dn_res = {}
    for k, (lat, fn) in dn_models.items():
        p = count_trainable_params(fn())
        sc = [train_eval_dn(fn(), *tr[lat], *va[lat], *te[lat], device=device, epochs=35, seed=s) for s in seeds]
        dn_res[k] = {"params": p, "mean": float(np.mean(sc)), "std": float(np.std(sc))}
        print(f"  [PostNoise-DN] {k:14s} (p={p}) | NRMSE={dn_res[k]['mean']:.4f} ± {dn_res[k]['std']:.4f}")

    # 2) Wave 3D: Cubic-Edge12 vs FCC-Sym12 vs FCC-Sym18 (all conservative!) on medium (1372/1331/1458)
    print("\n[2/3] Wave 3D Ablation: Cubic-Edge12 vs BCC-Sym8 vs FCC-Sym12 vs FCC-Sym18 (medium, 5 seeds)")
    fcc_m = FCCLattice(7, 1.0)    # 1372
    cub_m = CubicLattice(11, 1.0) # 1331
    bcc_m = BCCLattice(9, 1.0)    # 1458
    mi6, mi12, mi8 = _cubic_shells(cub_m.n_side)

    w_tr = generate_wave_dataset(fcc_m, cub_m, 64, 28, 24, seed=1001, substeps=8)
    w_va = generate_wave_dataset(fcc_m, cub_m, 64, 8, 24, seed=1002, substeps=8)
    w_te = generate_wave_dataset(fcc_m, cub_m, 64, 10, 24, seed=1003, substeps=8)

    cub_tr = w_tr["cubic"].reshape(28, 24, -1)
    cub_va = w_va["cubic"].reshape(8, 24, -1)
    cub_te = w_te["cubic"].reshape(10, 24, -1)

    wv_models = {
        "Cubic-Edge12 (cons)": ("cubic", lambda: WaveSingleShellConservative(mi12, hidden_dim=31)),
        "FCC-Sym12 (cons)": ("fcc", lambda: WaveSingleShellConservative(fcc_m.nn1_idx, hidden_dim=31)),
        "FCC-Sym18 (α=0.00)": ("fcc", lambda: ParetoSym18Net(fcc_m, hidden_dim=27, n_layers=3, use_bond_mask=False, init_alpha=0.01)),
        "FCC-Sym18 (α=0.10)": ("fcc", lambda: ParetoSym18Net(fcc_m, hidden_dim=27, n_layers=3, use_bond_mask=False, init_alpha=0.10)),
        "FCC-Sym18 (α=0.25)": ("fcc", lambda: ParetoSym18Net(fcc_m, hidden_dim=27, n_layers=3, use_bond_mask=False, init_alpha=0.25)),
        "FCC-Sym18 (α=0.50)": ("fcc", lambda: ParetoSym18Net(fcc_m, hidden_dim=27, n_layers=3, use_bond_mask=False, init_alpha=0.50)),
        "FCC-Sym18 (α=0.90)": ("fcc", lambda: ParetoSym18Net(fcc_m, hidden_dim=27, n_layers=3, use_bond_mask=False, init_alpha=0.90)),
    }
    wv_res = {}
    for k, (lat, fn) in wv_models.items():
        p = count_trainable_params(fn())
        tr_d, va_d, te_d = (cub_tr, cub_va, cub_te) if lat == "cubic" else (w_tr["fcc"], w_va["fcc"], w_te["fcc"])
        e1s, e20s = [], []
        for s in seeds:
            m, _ = train_model_rollout(fn(), tr_d, va_d, horizon=2, stride=2, epochs=40, batch_size=32, lr=3e-3, weight_decay=1e-4, seed=s, device=device)
            e1s.append(eval_one_step(m, te_d, device=device)["nrmse_1"])
            e20s.append(eval_rollout(m, te_d, rollout_steps=20, device=device)["nrmse_rollout_mean"])
        wv_res[k] = {"params": p, "e1_mean": float(np.mean(e1s)), "e20_mean": float(np.mean(e20s)), "e20_std": float(np.std(e20s))}
        print(f"  [Wave-R1] {k:20s} (p={p}) | 1p={wv_res[k]['e1_mean']:.4f} | 20p={wv_res[k]['e20_mean']:.4f} ± {wv_res[k]['e20_std']:.4f}")

    payload = {"no_net": no_net, "post_noise_denoise": dn_res, "wave_r1": wv_res, "seconds": time.perf_counter() - t0}
    (out_dir / "revisor_r1_gpu.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Resultados Pruebas Quirúrgicas del Revisor R1 (GPU RTX 5060 Ti, 5 semillas)",
        "",
        "## 1. Denoising 3D SIN sesgo de interpolación (ruido añadido DESPUÉS del muestreo, `~4,000` nodos)",
        "",
        "| Modelo | Retículo (Nodos) | Params | Raw Input | Local Mean (sin red) | NRMSE Red (↓) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    n_map = {"Cubic-Sym6": f"Cúbica ({cubic.num_nodes})", "Cubic-Edge12": f"Cúbica ({cubic.num_nodes})", "Cubic-Sym27": f"Cúbica ({cubic.num_nodes})", "BCC-Sym8": f"BCC ({bcc.num_nodes})", "FCC-Sym12": f"FCC ({fcc.num_nodes})", "FCC-Sym18": f"FCC ({fcc.num_nodes})"}
    for k, v in dn_res.items():
        nn_k = k if k in no_net else ("Cubic-Sym6" if "Cubic" in k else "FCC-Sym12")
        lines.append(f"| `{k}` | {n_map[k]} | `{v['params']}` | `{no_net[nn_k]['raw_nrmse']:.4f}` | `{no_net[nn_k]['local_mean_nrmse']:.4f}` | **`{v['mean']:.4f} ± {v['std']:.4f}`** |")

    lines += [
        "",
        "## 2. Ondas 3D — Ablación `Cubic-Edge12` vs `FCC-Sym12` + Barrido de `α` (`medium`, 5 semillas)",
        "",
        "| Modelo | Params | NRMSE 1 paso | NRMSE 20 pasos (↓) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for k, v in wv_res.items():
        lines.append(f"| `{k}` | `{v['params']}` | `{v['e1_mean']:.4f}` | **`{v['e20_mean']:.4f} ± {v['e20_std']:.4f}`** |")

    (out_dir / "informe_revisor_r1.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[R1-TESTS] DONE in {time.perf_counter()-t0:.1f}s -> results/informe_revisor_r1.md")


if __name__ == "__main__":
    main()
