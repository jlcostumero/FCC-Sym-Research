"""Generate CSV tables, Matplotlib plots, and an unbiased Markdown report."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _mean_std(vals: List[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr))


def _fmt(vals: List[float], digits: int = 4) -> str:
    m, s = _mean_std(vals)
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def _verdict_line(name: str, octet_vals: List[float], ref_vals: List[float], ref_name: str, lower_better: bool = True) -> str:
    om, osd = _mean_std(octet_vals)
    rm, rsd = _mean_std(ref_vals)
    diff_pct = (om - rm) / (abs(rm) + 1e-12) * 100.0
    if lower_better:
        if om < rm - 0.5 * (osd + rsd):
            status = "**Gana Octet**"
        elif om > rm + 0.5 * (osd + rsd):
            status = f"**Pierde Octet** (gana {ref_name})"
        else:
            status = "**Empate técnico** (solapamiento dentro de desviación)"
    else:
        if om > rm + 0.5 * (osd + rsd):
            status = "**Gana Octet**"
        elif om < rm - 0.5 * (osd + rsd):
            status = f"**Pierde Octet** (gana {ref_name})"
        else:
            status = "**Empate técnico**"
    return f"- **{name}:** Octet `{om:.4f} ± {osd:.4f}` vs {ref_name} `{rm:.4f} ± {rsd:.4f}` ({diff_pct:+.1f}%) → {status}"


def generate_report(results: Dict, out_dir: Path) -> Path:
    """Create summary CSV, plots, and Markdown report inside out_dir."""
    plots_dir = out_dir / "graficas"
    plots_dir.mkdir(parents=True, exist_ok=True)

    meta = results["meta"]
    cfg = results["model_configs"]
    runs_a = results["benchmark_a"]
    runs_b = results["benchmark_b"]
    ood_b = results["benchmark_b_ood"]
    costs = results["costs"]

    # Build flat summary DataFrame for CSV export.
    rows = []
    for bench_label, runs in [("A_wave3d", runs_a), ("B_octet_truss", runs_b)]:
        for r in runs:
            rows.append(
                {
                    "benchmark": bench_label,
                    "model": r["model"],
                    "fraction": r["fraction"],
                    "seed": r["seed"],
                    "nrmse_1": r["nrmse_1"],
                    "mse_1": r["mse_1"],
                    "nrmse_20_mean": r["nrmse_rollout_mean"],
                    "nrmse_step20": r["nrmse_step20"],
                    "anisotropy_cv": r["anisotropy_cv"],
                    "anisotropy_ratio": r["anisotropy_max_min_ratio"],
                    "train_seconds": r["train_seconds"],
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "resumen_metricas.csv", index=False)

    def pick(runs: List[Dict], model: str, frac: float, key: str) -> List[float]:
        return [float(r[key]) for r in runs if r["model"] == model and abs(r["fraction"] - frac) < 1e-6]

    # Plot 1: 1-step & 20-step NRMSE at 100% data
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = ["A: Onda 3D\n(1 paso)", "A: Onda 3D\n(20 pasos)"]
    oct_m = [_mean_std(pick(runs_a, "octet", 1.0, "nrmse_1"))[0], _mean_std(pick(runs_a, "octet", 1.0, "nrmse_rollout_mean"))[0]]
    oct_s = [_mean_std(pick(runs_a, "octet", 1.0, "nrmse_1"))[1], _mean_std(pick(runs_a, "octet", 1.0, "nrmse_rollout_mean"))[1]]
    ref_m = [_mean_std(pick(runs_a, "cubic", 1.0, "nrmse_1"))[0], _mean_std(pick(runs_a, "cubic", 1.0, "nrmse_rollout_mean"))[0]]
    ref_s = [_mean_std(pick(runs_a, "cubic", 1.0, "nrmse_1"))[1], _mean_std(pick(runs_a, "cubic", 1.0, "nrmse_rollout_mean"))[1]]
    x = np.arange(2)
    w = 0.34
    axes[0].bar(x - w / 2, oct_m, w, yerr=oct_s, capsize=4, label="OctetConv (12)", color="#1f77b4")
    axes[0].bar(x + w / 2, ref_m, w, yerr=ref_s, capsize=4, label="CubicCNN3D (27)", color="#ff7f0e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("NRMSE (menor es mejor)")
    axes[0].set_title("Benchmark A (100% datos)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    labels_b = ["B: Celosía\n(1 paso)", "B: Celosía\n(20 pasos)"]
    oct_mb = [_mean_std(pick(runs_b, "octet", 1.0, "nrmse_1"))[0], _mean_std(pick(runs_b, "octet", 1.0, "nrmse_rollout_mean"))[0]]
    oct_sb = [_mean_std(pick(runs_b, "octet", 1.0, "nrmse_1"))[1], _mean_std(pick(runs_b, "octet", 1.0, "nrmse_rollout_mean"))[1]]
    ref_mb = [_mean_std(pick(runs_b, "graph18", 1.0, "nrmse_1"))[0], _mean_std(pick(runs_b, "graph18", 1.0, "nrmse_rollout_mean"))[0]]
    ref_sb = [_mean_std(pick(runs_b, "graph18", 1.0, "nrmse_1"))[1], _mean_std(pick(runs_b, "graph18", 1.0, "nrmse_rollout_mean"))[1]]
    axes[1].bar(x - w / 2, oct_mb, w, yerr=oct_sb, capsize=4, label="OctetConv (12)", color="#1f77b4")
    axes[1].bar(x + w / 2, ref_mb, w, yerr=ref_sb, capsize=4, label="Graph18Net (18)", color="#2ca02c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels_b)
    axes[1].set_ylabel("NRMSE (menor es mejor)")
    axes[1].set_title("Benchmark B (100% datos, ID)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "comparativa_1y20_pasos.png", dpi=150)
    plt.close(fig)

    # Plot 2: Data efficiency (10%, 30%, 100%)
    fracs = sorted(meta["data_fractions"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, runs, ref_key, ref_lbl, ref_col, title in [
        (axes[0], runs_a, "cubic", "CubicCNN3D", "#ff7f0e", "Benchmark A: Eficiencia de datos"),
        (axes[1], runs_b, "graph18", "Graph18Net", "#2ca02c", "Benchmark B: Eficiencia de datos"),
    ]:
        om = [_mean_std(pick(runs, "octet", f, "nrmse_rollout_mean"))[0] for f in fracs]
        os_ = [_mean_std(pick(runs, "octet", f, "nrmse_rollout_mean"))[1] for f in fracs]
        rm = [_mean_std(pick(runs, ref_key, f, "nrmse_rollout_mean"))[0] for f in fracs]
        rs_ = [_mean_std(pick(runs, ref_key, f, "nrmse_rollout_mean"))[1] for f in fracs]
        xs = [int(f * 100) for f in fracs]
        ax.errorbar(xs, om, yerr=os_, marker="o", capsize=4, label="OctetConv (12)", color="#1f77b4")
        ax.errorbar(xs, rm, yerr=rs_, marker="s", capsize=4, label=ref_lbl, color=ref_col)
        ax.set_xticks(xs)
        ax.set_xlabel("% datos de entrenamiento")
        ax.set_ylabel("NRMSE medio (20 pasos)")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "eficiencia_datos.png", dpi=150)
    plt.close(fig)

    # Plot 3: Rollout error curves at 100% data
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, runs, ref_key, ref_lbl, ref_col, title in [
        (axes[0], runs_a, "cubic", "CubicCNN3D", "#ff7f0e", "Benchmark A: Error por paso"),
        (axes[1], runs_b, "graph18", "Graph18Net", "#2ca02c", "Benchmark B: Error por paso"),
    ]:
        for model_key, lbl, col in [("octet", "OctetConv (12)", "#1f77b4"), (ref_key, ref_lbl, ref_col)]:
            curves = np.array([r["per_step_nrmse"] for r in runs if r["model"] == model_key and abs(r["fraction"] - 1.0) < 1e-6])
            steps = np.arange(1, curves.shape[1] + 1)
            mu, sd = curves.mean(axis=0), curves.std(axis=0)
            ax.plot(steps, mu, label=lbl, color=col, linewidth=2)
            ax.fill_between(steps, np.maximum(mu - sd, 0.0), mu + sd, color=col, alpha=0.2)
        ax.set_xlabel("Paso autoregresivo")
        ax.set_ylabel("NRMSE")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "rollout_curvas.png", dpi=150)
    plt.close(fig)

    # Plot 4: Directional anisotropy (100% data)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, runs, ref_key, ref_lbl, ref_col, title in [
        (axes[0], runs_a, "cubic", "CubicCNN3D", "#ff7f0e", "Benchmark A: Error por dirección"),
        (axes[1], runs_b, "graph18", "Graph18Net", "#2ca02c", "Benchmark B: Error por dirección"),
    ]:
        oct_full = [r["per_direction"] for r in runs if r["model"] == "octet" and abs(r["fraction"] - 1.0) < 1e-6]
        ref_full = [r["per_direction"] for r in runs if r["model"] == ref_key and abs(r["fraction"] - 1.0) < 1e-6]
        dir_labels = sorted(oct_full[0].keys())
        om = [np.mean([d[k] for d in oct_full]) for k in dir_labels]
        rm = [np.mean([d[k] for d in ref_full]) for k in dir_labels]
        xd = np.arange(len(dir_labels))
        ax.bar(xd - 0.18, om, 0.35, label="OctetConv (12)", color="#1f77b4")
        ax.bar(xd + 0.18, rm, 0.35, label=ref_lbl, color=ref_col)
        ax.set_xticks(xd)
        ax.set_xticklabels(dir_labels, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("NRMSE medio (20 pasos)")
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "anisotropia_direccional.png", dpi=150)
    plt.close(fig)

    # Plot 5: OOD broken bonds in Benchmark B
    ood_fracs = sorted({float(r["broken_frac"]) for r in ood_b})
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for model_key, lbl, col, mk in [("octet", "OctetConv (12)", "#1f77b4", "o"), ("graph18", "Graph18Net (18)", "#2ca02c", "s")]:
        ms, ss = [], []
        for bf in ood_fracs:
            vals = [float(r["nrmse_rollout_mean"]) for r in ood_b if r["model"] == model_key and abs(float(r["broken_frac"]) - bf) < 1e-6]
            m, s = _mean_std(vals)
            ms.append(m)
            ss.append(s)
        xs = [int(round(bf * 100)) for bf in ood_fracs]
        ax.errorbar(xs, ms, yerr=ss, marker=mk, capsize=4, label=lbl, color=col, linewidth=2)
    ax.axvspan(max(meta["train_broken_fracs"]) * 100, max(ood_fracs) * 100 + 2, color="#d62728", alpha=0.08, label="Zona OOD (no vista)")
    ax.set_xlabel("% de barras rotas")
    ax.set_ylabel("NRMSE medio (20 pasos)")
    ax.set_title("Benchmark B: Generalización a barras rotas no vistas (OOD)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "ood_barras_rotas.png", dpi=150)
    plt.close(fig)

    # Compose Markdown report
    lines: List[str] = []
    lines.append("# Informe Experimental: Celosía Octet (FCC, 12 vecinos) vs CNN 3D Cúbica y GraphNet (18 vecinos)")
    lines.append("")
    lines.append(f"- **Modo:** `{meta['mode']}` | **Dispositivo:** `{meta['device']}` | **Semillas:** `{meta['seeds']}`")
    lines.append(f"- **Nodos Benchmark A:** FCC = `{meta['fcc_nodes']}` vs Cúbica = `{meta['cubic_nodes']}` (diferencia `{meta['node_diff_pct']:.2f}%`)")
    lines.append(f"- **Malla fina A (FDTD 4º orden):** `{meta['fine_n']}^3` con condiciones periódicas")
    lines.append(f"- **Barras rotas B (train/ID):** `{meta['train_broken_fracs']}` | **OOD (test no visto):** `{meta['ood_broken_fracs']}`")
    lines.append(f"- **Presupuesto idéntico:** `AdamW(lr={meta['lr']}, wd={meta['weight_decay']})`, `{meta['epochs']}` épocas, `batch_size={meta['batch_size']}`, `CosineAnnealingLR`")
    lines.append("")
    lines.append("## 1. Paridad de Parámetros y Coste de Inferencia")
    lines.append("")
    lines.append("| Modelo | Benchmark | Hidden dim | Parámetros | Latencia mediana (ms/paso) | Latencia p95 (ms) | Memoria pico (MB) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for key, label, bench in [
        ("bench_a_octet", "OctetConv (12)", "A"),
        ("bench_a_cubic", "CubicCNN3D (27)", "A"),
        ("bench_b_octet", "OctetConv (12)", "B"),
        ("bench_b_graph18", "Graph18Net (18)", "B"),
    ]:
        c = cfg[key]
        ct = costs[key]
        lines.append(
            f"| {label} | {bench} | {c['hidden_dim']} | {c['params']} | {ct['latency_ms_median']:.3f} | {ct['latency_ms_p95']:.3f} | {ct['peak_mem_mb']:.3f} |"
        )
    rel_a = abs(cfg["bench_a_cubic"]["params"] - cfg["bench_a_octet"]["params"]) / cfg["bench_a_octet"]["params"] * 100
    rel_b = abs(cfg["bench_b_graph18"]["params"] - cfg["bench_b_octet"]["params"]) / cfg["bench_b_octet"]["params"] * 100
    lines.append("")
    lines.append(f"Diferencia relativa de parámetros: **A = {rel_a:.2f}%**, **B = {rel_b:.2f}%** (objetivo ≤ 5.0%).")
    lines.append("")
    lines.append("## 2. Resultados Benchmark A — Onda 3D Continua Isótropa (Neutro)")
    lines.append("")
    lines.append("| Datos | Modelo | NRMSE 1 paso | NRMSE 20 pasos (medio) | NRMSE paso 20 | Anisotropía (CV) | Ratio Máx/Mín |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
    for f in fracs:
        for mk, ml in [("octet", "OctetConv (12)"), ("cubic", "CubicCNN3D (27)")]:
            lines.append(
                f"| {int(f*100)}% | {ml} | {_fmt(pick(runs_a, mk, f, 'nrmse_1'))} | "
                f"{_fmt(pick(runs_a, mk, f, 'nrmse_rollout_mean'))} | "
                f"{_fmt(pick(runs_a, mk, f, 'nrmse_step20'))} | "
                f"{_fmt(pick(runs_a, mk, f, 'anisotropy_cv'))} | "
                f"{_fmt(pick(runs_a, mk, f, 'anisotropy_max_min_ratio'), 3)} |"
            )
    lines.append("")
    lines.append("## 3. Resultados Benchmark B — Celosía Octet Masas-Muelles (ID)")
    lines.append("")
    lines.append("| Datos | Modelo | NRMSE 1 paso | NRMSE 20 pasos (medio) | NRMSE paso 20 | Anisotropía (CV) | Ratio Máx/Mín |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
    for f in fracs:
        for mk, ml in [("octet", "OctetConv (12)"), ("graph18", "Graph18Net (18)")]:
            lines.append(
                f"| {int(f*100)}% | {ml} | {_fmt(pick(runs_b, mk, f, 'nrmse_1'))} | "
                f"{_fmt(pick(runs_b, mk, f, 'nrmse_rollout_mean'))} | "
                f"{_fmt(pick(runs_b, mk, f, 'nrmse_step20'))} | "
                f"{_fmt(pick(runs_b, mk, f, 'anisotropy_cv'))} | "
                f"{_fmt(pick(runs_b, mk, f, 'anisotropy_max_min_ratio'), 3)} |"
            )
    lines.append("")
    lines.append("## 4. Benchmark B — Generalización a Barras Rotas No Vistas (OOD)")
    lines.append("")
    lines.append("| % Barras rotas | Zona | OctetConv (12) NRMSE 20p | Graph18Net (18) NRMSE 20p |")
    lines.append("| :---: | :---: | :---: | :---: |")
    train_set = set(meta["train_broken_fracs"])
    for bf in ood_fracs:
        zone = "ID" if bf in train_set else "**OOD**"
        ov = [float(r["nrmse_rollout_mean"]) for r in ood_b if r["model"] == "octet" and abs(float(r["broken_frac"]) - bf) < 1e-6]
        gv = [float(r["nrmse_rollout_mean"]) for r in ood_b if r["model"] == "graph18" and abs(float(r["broken_frac"]) - bf) < 1e-6]
        lines.append(f"| {int(round(bf*100))}% | {zone} | {_fmt(ov)} | {_fmt(gv)} |")
    lines.append("")
    lines.append("## 5. Veredicto Imparcial (incluyendo dónde pierde Octet)")
    lines.append("")
    lines.append(_verdict_line("A — 1 paso (100%)", pick(runs_a, "octet", 1.0, "nrmse_1"), pick(runs_a, "cubic", 1.0, "nrmse_1"), "CubicCNN3D"))
    lines.append(_verdict_line("A — 20 pasos (100%)", pick(runs_a, "octet", 1.0, "nrmse_rollout_mean"), pick(runs_a, "cubic", 1.0, "nrmse_rollout_mean"), "CubicCNN3D"))
    lines.append(_verdict_line("A — Anisotropía CV (100%)", pick(runs_a, "octet", 1.0, "anisotropy_cv"), pick(runs_a, "cubic", 1.0, "anisotropy_cv"), "CubicCNN3D"))
    lines.append(_verdict_line("A — 20 pasos (10% datos)", pick(runs_a, "octet", 0.1, "nrmse_rollout_mean"), pick(runs_a, "cubic", 0.1, "nrmse_rollout_mean"), "CubicCNN3D"))
    lines.append(_verdict_line("B — 1 paso (100%)", pick(runs_b, "octet", 1.0, "nrmse_1"), pick(runs_b, "graph18", 1.0, "nrmse_1"), "Graph18Net"))
    lines.append(_verdict_line("B — 20 pasos (100%)", pick(runs_b, "octet", 1.0, "nrmse_rollout_mean"), pick(runs_b, "graph18", 1.0, "nrmse_rollout_mean"), "Graph18Net"))
    for bf in sorted(set(meta["ood_broken_fracs"])):
        ov = [float(r["nrmse_rollout_mean"]) for r in ood_b if r["model"] == "octet" and abs(float(r["broken_frac"]) - bf) < 1e-6]
        gv = [float(r["nrmse_rollout_mean"]) for r in ood_b if r["model"] == "graph18" and abs(float(r["broken_frac"]) - bf) < 1e-6]
        lines.append(_verdict_line(f"B — OOD {int(round(bf*100))}% barras rotas", ov, gv, "Graph18Net"))
    lines.append("")
    lines.append("## 6. Gráficas")
    lines.append("")
    for g_name, g_title in [
        ("comparativa_1y20_pasos.png", "Comparativa 1 y 20 pasos"),
        ("rollout_curvas.png", "Curvas de error en rollout de 20 pasos"),
        ("eficiencia_datos.png", "Eficiencia de datos (10%, 30%, 100%)"),
        ("anisotropia_direccional.png", "Anisotropía direccional"),
        ("ood_barras_rotas.png", "Generalización OOD a barras rotas"),
    ]:
        lines.append(f"### {g_title}")
        lines.append(f"![{g_title}](graficas/{g_name})")
        lines.append("")

    report_path = out_dir / "informe.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
