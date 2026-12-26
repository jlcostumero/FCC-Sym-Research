"""Final GPU hardening run (Paper 1): 5 seeds, common 64^3 reference, Cubic-Sym27 in BOTH tasks.

Scales (matched node counts, common fine_n=64^3 sampling to eliminate divisor artifacts):
- small : FCC n=5 (500 nodes)  vs Cubic n=8  (512 nodes)   [Δ=2.3%]
- medium: FCC n=7 (1372 nodes) vs Cubic n=11 (1331 nodes)  [Δ=3.0%]
- large : FCC n=10 (4000 nodes) vs Cubic n=16 (4096 nodes) [Δ=2.3%]
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, TensorDataset

from pareto_sym18 import ParetoSym18Net
from src.eval_metrics import eval_one_step, eval_rollout, measure_cost
from src.geometry.lattices import CubicLattice, FCCLattice
from src.geometry.sampling import sample_trilinear_periodic
from src.models.cubic_cnn3d import CubicCNN3D
from src.models.octet_sym import OctetSymConvNet
from src.models.param_match import find_best_hidden_dim
from src.simulators.wave_3d import generate_wave_dataset
from src.train_rollout import train_model_rollout


def _build_cubic_shells(n: int):
    idx_map = np.arange(n * n * n, dtype=np.int64).reshape(n, n, n)
    faces, edges, corners = [], [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                m = abs(dx) + abs(dy) + abs(dz)
                if m == 0:
                    continue
                rolled = np.roll(np.roll(np.roll(idx_map, -dx, 0), -dy, 1), -dz, 2).reshape(-1)
                if m == 1:
                    faces.append(rolled)
                elif m == 2:
                    edges.append(rolled)
                else:
                    corners.append(rolled)
    return np.stack(faces, 1), np.stack(edges, 1), np.stack(corners, 1)


class PureCubicCNN3D(nn.Module):
    def __init__(self, hidden_dim: int = 12, n_layers: int = 3) -> None:
        super().__init__()
        self.stem = nn.Conv3d(1, hidden_dim, 1)
        self.layers = nn.ModuleList([nn.Conv3d(hidden_dim, hidden_dim, 3, padding=1, padding_mode="circular") for _ in range(n_layers)])
        self.act = nn.GELU()
        self.head = nn.Conv3d(hidden_dim, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.stem(x.unsqueeze(1)))
        for l in self.layers:
            h = h + self.act(l(h))
        return x + self.head(h).squeeze(1)


class _CubicSym27Layer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(4 * hidden_dim, hidden_dim)

    def forward(self, h: torch.Tensor, i6, i12, i8) -> torch.Tensor:
        return self.proj(torch.cat([h, (h[:, i6, :] - h.unsqueeze(2)).sum(2), (h[:, i12, :] - h.unsqueeze(2)).sum(2), (h[:, i8, :] - h.unsqueeze(2)).sum(2)], -1))


class PureCubicSym27(nn.Module):
    def __init__(self, i6, i12, i8, hidden_dim: int = 31, n_layers: int = 3) -> None:
        super().__init__()
        self.register_buffer("i6", torch.from_numpy(i6).long())
        self.register_buffer("i12", torch.from_numpy(i12).long())
        self.register_buffer("i8", torch.from_numpy(i8).long())
        self.stem = nn.Linear(1, hidden_dim)
        self.layers = nn.ModuleList([_CubicSym27Layer(hidden_dim) for _ in range(n_layers)])
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.reshape(x.shape[0], -1)
        h = self.act(self.stem(xf.unsqueeze(-1)))
        for l in self.layers:
            h = h + self.act(l(h, self.i6, self.i12, self.i8))
        return (xf + self.head(h).squeeze(-1)).reshape_as(x)


class WaveCubicSym27(nn.Module):
    """Oh-symmetric 3x3x3 cubic wave network WITH learnable conservative 3-shell Laplacian (fair parity vs FCC-Sym18)."""

    def __init__(self, i6, i12, i8, hidden_dim: int = 31, n_layers: int = 3) -> None:
        super().__init__()
        self.register_buffer("i6", torch.from_numpy(i6).long())
        self.register_buffer("i12", torch.from_numpy(i12).long())
        self.register_buffer("i8", torch.from_numpy(i8).long())
        self.raw_k6 = nn.Parameter(torch.tensor(-2.0))
        self.raw_k12 = nn.Parameter(torch.tensor(-3.0))
        self.raw_k8 = nn.Parameter(torch.tensor(-3.5))
        self.stem = nn.Linear(2, hidden_dim)
        self.layers = nn.ModuleList([_CubicSym27Layer(hidden_dim) for _ in range(n_layers)])
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, u_prev: torch.Tensor, u_curr: torch.Tensor, nbr_mask=None) -> torch.Tensor:
        b = u_curr.shape[0]
        up, uc = u_prev.reshape(b, -1), u_curr.reshape(b, -1)
        l6 = (uc[:, self.i6] - uc.unsqueeze(-1)).sum(-1)
        l12 = (uc[:, self.i12] - uc.unsqueeze(-1)).sum(-1)
        l8 = (uc[:, self.i8] - uc.unsqueeze(-1)).sum(-1)
        phys = F.softplus(self.raw_k6) * l6 + F.softplus(self.raw_k12) * l12 + F.softplus(self.raw_k8) * l8
        h = self.act(self.stem(torch.stack([up, uc], dim=-1)))
        for l in self.layers:
            h = h + self.act(l(h, self.i6, self.i12, self.i8))
        out = 2.0 * uc - up + phys + self.head(h).squeeze(-1)
        return out.reshape_as(u_curr)


class _PureFCC12Layer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(4 * hidden_dim, hidden_dim)

    def forward(self, h: torch.Tensor, idx12) -> torch.Tensor:
        hn = h[:, idx12, :]
        d = hn - h.unsqueeze(2)
        return self.proj(torch.cat([h, d.sum(2), hn.mean(2), d.abs().mean(2)], -1))


class PureFCCSym12(nn.Module):
    def __init__(self, idx12, hidden_dim: int = 31, n_layers: int = 3) -> None:
        super().__init__()
        self.register_buffer("idx12", torch.from_numpy(idx12).long())
        self.stem = nn.Linear(1, hidden_dim)
        self.layers = nn.ModuleList([_PureFCC12Layer(hidden_dim) for _ in range(n_layers)])
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.stem(x.unsqueeze(-1)))
        for l in self.layers:
            h = h + self.act(l(h, self.idx12))
        return x + self.head(h).squeeze(-1)


class _PureFCC18Layer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(5 * hidden_dim, hidden_dim)

    def forward(self, h: torch.Tensor, i12, i6) -> torch.Tensor:
        h1, h2 = h[:, i12, :], h[:, i6, :]
        return self.proj(torch.cat([h, (h1 - h.unsqueeze(2)).sum(2), h1.mean(2), (h2 - h.unsqueeze(2)).sum(2), h2.mean(2)], -1))


class PureFCCSym18(nn.Module):
    def __init__(self, i12, i6, hidden_dim: int = 27, n_layers: int = 3) -> None:
        super().__init__()
        self.register_buffer("i12", torch.from_numpy(i12).long())
        self.register_buffer("i6", torch.from_numpy(i6).long())
        self.stem = nn.Linear(1, hidden_dim)
        self.layers = nn.ModuleList([_PureFCC18Layer(hidden_dim) for _ in range(n_layers)])
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.stem(x.unsqueeze(-1)))
        for l in self.layers:
            h = h + self.act(l(h, self.i12, self.i6))
        return x + self.head(h).squeeze(-1)


def gen_denoising(fcc, cubic, fine_n: int, n_samples: int, seed: int, noise_std: float = 0.28):
    rng = np.random.default_rng(seed)
    fx, fy, cx, cy = [], [], [], []
    # Fixed physical correlation length sigma = 4.0..7.2 voxels on common fine_n=64^3
    for _ in range(n_samples):
        clean = gaussian_filter(rng.normal(0.0, 1.0, (fine_n, fine_n, fine_n)), sigma=rng.uniform(4.0, 7.2), mode="wrap")
        clean /= np.std(clean) + 1e-8
        noisy = clean + rng.normal(0.0, noise_std, clean.shape)
        fy.append(sample_trilinear_periodic(clean.astype(np.float32), fcc.coords, 1.0))
        fx.append(sample_trilinear_periodic(noisy.astype(np.float32), fcc.coords, 1.0))
        cy.append(sample_trilinear_periodic(clean.astype(np.float32), cubic.coords, 1.0).reshape(cubic.shape))
        cx.append(sample_trilinear_periodic(noisy.astype(np.float32), cubic.coords, 1.0).reshape(cubic.shape))
    return np.asarray(fx, np.float32), np.asarray(fy, np.float32), np.asarray(cx, np.float32), np.asarray(cy, np.float32)


def train_eval_denoise(model: nn.Module, x_tr, y_tr, x_va, y_va, x_te, y_te, device: str, epochs: int = 35, seed: int = 0) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    model = model.to(dev)
    dl = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()
    xv, yv = torch.from_numpy(x_va).to(dev), torch.from_numpy(y_va).to(dev)
    best_v, best_s = float("inf"), copy.deepcopy(model.state_dict())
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
        if vl < best_v:
            best_v, best_s = vl, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_s)
    model.eval()
    xt = torch.from_numpy(x_te).to(dev)
    with torch.no_grad():
        pred = model(xt).cpu().numpy()
    nrmse = float(np.sqrt(np.mean((pred - y_te) ** 2)) / (np.sqrt(np.mean(y_te ** 2)) + 1e-8))
    xb = xt[:8]
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
    for _ in range(8):
        with torch.no_grad():
            _ = model(xb)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    lats = []
    for _ in range(40):
        ts = time.perf_counter()
        with torch.no_grad():
            _ = model(xb)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        lats.append((time.perf_counter() - ts) * 1000.0)
    return {"nrmse": nrmse, "lat_ms": float(np.median(lats)), "vram_mb": float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2) if dev.type == "cuda" else 0.0)}


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[BLINDAJE] Device: {device} ({gpu_name}) | PyTorch={torch.__version__}")

    out_dir = Path("results")
    figs_dir = out_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Common 64^3 reference grid for ALL scales!
    scales = [
        ("small", 5, 8, 64),    # FCC=500  vs Cubic=512  (Δ=2.3%)
        ("medium", 7, 11, 64),  # FCC=1372 vs Cubic=1331 (Δ=3.0%)
        ("large", 10, 16, 64),  # FCC=4000 vs Cubic=4096 (Δ=2.3%)
    ]
    seeds = [0, 1, 2, 3, 4]
    all_dn, all_wv, meta_scales = {}, {}, {}

    for name, fcc_n, cub_n, fine_n in scales:
        tm = time.perf_counter()
        fcc = FCCLattice(fcc_n, box_size=1.0)
        cubic = CubicLattice(cub_n, box_size=1.0)
        i6, i12, i8 = _build_cubic_shells(cubic.n_side)
        meta_scales[name] = {"fcc": fcc.num_nodes, "cubic": cubic.num_nodes, "fine_n": fine_n}
        print(f"\n=== {name.upper()} (FCC={fcc.num_nodes} | Cubic={cubic.num_nodes} | fine={fine_n}^3) ===")

        # 1) Pure 3D Denoising (NO physical Laplacian)
        dn_tr = gen_denoising(fcc, cubic, fine_n, 120, 101)
        dn_va = gen_denoising(fcc, cubic, fine_n, 30, 102)
        dn_te = gen_denoising(fcc, cubic, fine_n, 40, 103)
        dn_b = {
            "CubicCNN3D": (True, lambda d: PureCubicCNN3D(hidden_dim=d)),
            "Cubic-Sym27": (True, lambda d: PureCubicSym27(i6, i12, i8, hidden_dim=d)),
            "FCC-Sym12": (False, lambda d: PureFCCSym12(fcc.nn1_idx, hidden_dim=d)),
            "FCC-Sym18": (False, lambda d: PureFCCSym18(fcc.nn1_idx, fcc.nn2_idx, hidden_dim=d)),
        }
        all_dn[name] = {}
        for k, (is_c, fn) in dn_b.items():
            hd, pr = find_best_hidden_dim(fn, target_params=11500, min_dim=4, max_dim=48)
            xtr, ytr = (dn_tr[2], dn_tr[3]) if is_c else (dn_tr[0], dn_tr[1])
            xva, yva = (dn_va[2], dn_va[3]) if is_c else (dn_va[0], dn_va[1])
            xte, yte = (dn_te[2], dn_te[3]) if is_c else (dn_te[0], dn_te[1])
            rs = [train_eval_denoise(fn(hd), xtr, ytr, xva, yva, xte, yte, device=device, epochs=35, seed=s) for s in seeds]
            all_dn[name][k] = {
                "params": pr, "hidden": hd,
                "nrmse_mean": float(np.mean([r["nrmse"] for r in rs])),
                "nrmse_std": float(np.std([r["nrmse"] for r in rs])),
                "lat_ms": float(np.median([r["lat_ms"] for r in rs])),
                "vram_mb": float(np.max([r["vram_mb"] for r in rs])),
            }
            d = all_dn[name][k]
            print(f"  [Denoise] {k:12s} (p={pr}) | {d['nrmse_mean']:.4f}±{d['nrmse_std']:.4f} | {d['lat_ms']:.3f}ms")

        # 2) Wave 3D (now WITH Cubic-Sym27 conservative baseline for total fairness!)
        w_tr = generate_wave_dataset(fcc, cubic, fine_n, 28, 24, seed=1001, substeps=8)
        w_va = generate_wave_dataset(fcc, cubic, fine_n, 8, 24, seed=1002, substeps=8)
        w_te = generate_wave_dataset(fcc, cubic, fine_n, 10, 24, seed=1003, substeps=8)
        w_b = {
            "CubicCNN3D": (True, lambda d: CubicCNN3D(hidden_dim=d, n_layers=3)),
            "Cubic-Sym27": (True, lambda d: WaveCubicSym27(i6, i12, i8, hidden_dim=d, n_layers=3)),
            "FCC-Sym12": (False, lambda d: OctetSymConvNet(fcc, hidden_dim=d, n_layers=3, use_bond_mask=False)),
            "FCC-Sym18": (False, lambda d: ParetoSym18Net(fcc, hidden_dim=d, n_layers=3, use_bond_mask=False, init_alpha=0.25)),
        }
        all_wv[name] = {}
        for k, (is_c, fn) in w_b.items():
            hd, pr = find_best_hidden_dim(fn, target_params=11500, min_dim=4, max_dim=48)
            tr, va, te = (w_tr["cubic"], w_va["cubic"], w_te["cubic"]) if is_c else (w_tr["fcc"], w_va["fcc"], w_te["fcc"])
            e1s, e20s, lats, vrams = [], [], [], []
            for s in seeds:
                m, _ = train_model_rollout(fn(hd), tr, va, horizon=2, stride=2, epochs=40, batch_size=32, lr=3e-3, weight_decay=1e-4, seed=s, device=device)
                e1s.append(eval_one_step(m, te, device=device)["nrmse_1"])
                e20s.append(eval_rollout(m, te, rollout_steps=20, device=device)["nrmse_rollout_mean"])
                ct = measure_cost(m, te[:4, 0], te[:4, 1], device=device)
                lats.append(ct["latency_ms_median"])
                vrams.append(ct["peak_mem_mb"])
            all_wv[name][k] = {
                "params": pr, "hidden": hd,
                "nrmse_1_mean": float(np.mean(e1s)),
                "nrmse_20_mean": float(np.mean(e20s)),
                "nrmse_20_std": float(np.std(e20s)),
                "lat_ms": float(np.median(lats)),
                "vram_mb": float(np.max(vrams)),
            }
            w = all_wv[name][k]
            print(f"  [Wave3D ] {k:12s} (p={pr}) | 1p={w['nrmse_1_mean']:.4f} 20p={w['nrmse_20_mean']:.4f}±{w['nrmse_20_std']:.4f} | {w['lat_ms']:.3f}ms")
        print(f"  Done {name} in {time.perf_counter()-tm:.1f}s")

    payload = {"gpu": gpu_name, "seeds": seeds, "scales": meta_scales, "denoising": all_dn, "wave": all_wv, "total_seconds": time.perf_counter() - t0}
    (out_dir / "blindaje_gpu.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Figures
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    xs = [meta_scales[s[0]]["fcc"] for s in scales]
    for k, col, mk in [("CubicCNN3D", "#ff7f0e", "s"), ("Cubic-Sym27", "#8c564b", "^"), ("FCC-Sym12", "#1f77b4", "o"), ("FCC-Sym18", "#2ca02c", "D")]:
        axes[0].errorbar(xs, [all_dn[s[0]][k]["nrmse_mean"] for s in scales], yerr=[all_dn[s[0]][k]["nrmse_std"] for s in scales], marker=mk, capsize=4, linewidth=2, color=col, label=k)
        axes[1].errorbar(xs, [all_wv[s[0]][k]["nrmse_20_mean"] for s in scales], yerr=[all_wv[s[0]][k]["nrmse_20_std"] for s in scales], marker=mk, capsize=4, linewidth=2, color=col, label=k)
    axes[0].set_title("Denoising 3D (malla común 64³, 5 semillas)")
    axes[0].set_xlabel("Nodos")
    axes[0].set_ylabel("NRMSE (↓ mejor)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Ondas 3D — 20 pasos (con Cubic-Sym27)")
    axes[1].set_xlabel("Nodos")
    axes[1].set_ylabel("NRMSE medio 20p (↓ mejor)")
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figs_dir / "blindaje_scaling_5seeds.png", dpi=160)
    plt.close(fig)

    lines = [
        f"# Resultados Finales de Blindaje (Paper 1) — {gpu_name}",
        "",
        f"- **Malla común de referencia:** `64³` para todas las escalas | **Semillas:** `{seeds}` | **Tiempo:** `{time.perf_counter()-t0:.1f} s`.",
        "",
        "## 1. Denoising 3D Puro (SIN esqueleto físico)",
        "",
        "| Escala | Nodos (FCC/Cúb.) | `CubicCNN3D` | `Cubic-Sym27` ($O_h$) | `FCC-Sym12` | `FCC-Sym18` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, _, _, _ in scales:
        sn = f"{meta_scales[name]['fcc']}/{meta_scales[name]['cubic']}"
        cells = [f"`{all_dn[name][k]['nrmse_mean']:.4f} ± {all_dn[name][k]['nrmse_std']:.4f}`" for k in ["CubicCNN3D", "Cubic-Sym27", "FCC-Sym12", "FCC-Sym18"]]
        lines.append(f"| `{name}` | `{sn}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 2. Ondas 3D Continuas (20 pasos, con `Cubic-Sym27` conservativa)",
        "",
        "| Escala | Nodos | `CubicCNN3D` | `Cubic-Sym27` | `FCC-Sym12` | `FCC-Sym18` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, _, _, _ in scales:
        sn = f"{meta_scales[name]['fcc']}/{meta_scales[name]['cubic']}"
        cells = [f"`{all_wv[name][k]['nrmse_20_mean']:.4f} ± {all_wv[name][k]['nrmse_20_std']:.4f}`" for k in ["CubicCNN3D", "Cubic-Sym27", "FCC-Sym12", "FCC-Sym18"]]
        lines.append(f"| `{name}` | `{sn}` | " + " | ".join(cells) + " |")

    lines += ["", "![Blindaje Scaling](figures/blindaje_scaling_5seeds.png)", ""]
    (out_dir / "informe_blindaje.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[BLINDAJE] DONE in {time.perf_counter()-t0:.1f}s -> results/informe_blindaje.md")


if __name__ == "__main__":
    main()
