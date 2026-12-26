"""Generate publication-grade figures (v1.1.0, Post-R3) for FCC-Sym-Research.

Reads verified JSON artifacts in results/ and writes 300-DPI PNG + PDF figures:
  - fig1_denoising_artifact.png / .pdf  (Spurious pre-sampling artifact vs strict [h, lap_s] post-sampling denoising)
  - fig2_wave3d_r2_15seeds.png / .pdf   (4 models: Cubic-Sym6, FCC-Sym12, FCC-Sym18, Cubic-Sym27 across Medium 15 seeds & Large 5 seeds)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
    })


def plot_fig1_denoising(res_dir: Path, fig_dir: Path) -> None:
    r1 = json.loads((res_dir / "revisor_r1_gpu.json").read_text(encoding="utf-8"))
    r3 = json.loads((res_dir / "revisor_r3_decisive.json").read_text(encoding="utf-8"))
    bl = json.loads((res_dir / "blindaje_gpu.json").read_text(encoding="utf-8"))

    # Panel A: Artifact comparison (Pre-sampling vs Strict post-sampling noise at ~4k nodes)
    models_a = ["Cubic-Sym27", "FCC-Sym12", "FCC-Sym18"]
    pre_vals = [bl["denoising"]["large"][m]["nrmse_mean"] for m in models_a]
    post_vals = [r3["strict_post_noise_denoise"][m]["mean"] for m in models_a]

    # Panel B: Corrected post-sampling denoising with STRICT [h, lap_s] across all 6 Oh lattices
    models_b = ["BCC-Sym8", "Cubic-Sym6", "FCC-Sym18", "Cubic-Sym27", "FCC-Sym12", "Cubic-Edge12"]
    nn_means = [r3["strict_post_noise_denoise"][m]["mean"] for m in models_b]
    nn_stds = [r3["strict_post_noise_denoise"][m]["std"] for m in models_b]
    local_map = {
        "Cubic-Sym27": r1["no_net"]["Cubic-Sym6"]["local_mean_nrmse"],
        "FCC-Sym18": r1["no_net"]["FCC-Sym12"]["local_mean_nrmse"],
        "FCC-Sym12": r1["no_net"]["FCC-Sym12"]["local_mean_nrmse"],
        "BCC-Sym8": r1["no_net"]["BCC-Sym8"]["local_mean_nrmse"],
        "Cubic-Sym6": r1["no_net"]["Cubic-Sym6"]["local_mean_nrmse"],
        "Cubic-Edge12": r1["no_net"]["Cubic-Edge12"]["local_mean_nrmse"],
    }
    local_vals = [local_map[m] for m in models_b]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"width_ratios": [1.0, 1.35]})

    x = np.arange(len(models_a))
    w = 0.35
    b1 = ax1.bar(x - w / 2, pre_vals, w, label="Pre-sampling noise (artifact)", color="#D55E00", alpha=0.85)
    b2 = ax1.bar(x + w / 2, post_vals, w, label="Post-sampling strict [h, lap_s]", color="#0072B2", alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models_a, rotation=10)
    ax1.set_ylabel("Test NRMSE (lower is better)")
    ax1.set_title("(a) Interpolation Artifact in 3D Denoising (~4k nodes)")
    ax1.set_ylim(0, 0.215)
    ax1.legend(frameon=True, loc="upper left", fontsize=8.0)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    # Clean annotation strictly above the bars (zero overlap!)
    ax1.annotate(
        "Spurious -35% gain\nvanishes post-sampling",
        xy=(1 - w / 2, pre_vals[1] + 0.015),
        xytext=(1.82, 0.184),
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
        fontsize=8.2,
        fontweight="bold",
        color="#222222",
    )

    xb = np.arange(len(models_b))
    colors_b = ["#56B4E9", "#0072B2", "#009E73", "#7F7F7F", "#009E73", "#CC79A7"]
    bars_b = ax2.bar(xb, nn_means, yerr=nn_stds, capsize=3, color=colors_b, alpha=0.9, label="Strict [h, lap_s] network (5 seeds)")
    ax2.scatter(xb, local_vals, color="#222222", marker="D", s=34, zorder=5, label="No-network local mean")
    ax2.axhline(0.277, color="#B22222", linestyle=":", linewidth=1.2, label="Raw noisy input (~0.277)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(models_b, rotation=20, ha="right")
    ax2.set_ylabel("Test NRMSE (lower is better)")
    ax2.set_title("(b) Corrected Post-Sampling Denoising (Strict [h, lap_s])")
    ax2.set_ylim(0, 0.315)
    ax2.legend(frameon=True, loc="upper left", fontsize=8.0)
    for bar, std in zip(bars_b, nn_stds):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + std + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_denoising_artifact.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_denoising_artifact.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_wave3d(res_dir: Path, fig_dir: Path) -> None:
    r2 = json.loads((res_dir / "revisor_r2_final.json").read_text(encoding="utf-8"))
    r3 = json.loads((res_dir / "revisor_r3_decisive.json").read_text(encoding="utf-8"))

    models = ["Cubic-Sym6", "FCC-Sym12", "FCC-Sym18", "Cubic-Sym27"]
    short_labels = ["Cubic-6\n(S=1, C=43)", "FCC-12\n(S=1, C=43)", "FCC-18\n(S=2, C=35)", "Cubic-27\n(S=3, C=31)"]
    colors = ["#0072B2", "#009E73", "#56B4E9", "#D55E00"]

    def get_med_vals(m: str, key: str):
        if m == "Cubic-Sym6":
            return r3["cubic_sym6_medium_15seeds"][key]["values"]
        return r2["medium_15seeds"][m][key]["values"]

    def get_lrg(m: str, key: str):
        if m == "Cubic-Sym6":
            return r3["cubic_sym6_large_5seeds"][key]
        return r2["large_5seeds"][m][key]

    e20_m = [get_med_vals(m, "e20") for m in models]
    e50_m = [get_med_vals(m, "e50") for m in models]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.4))
    pos = np.arange(len(models))
    rng = np.random.default_rng(42)

    # Panel A: Medium 20-step (15 paired seeds)
    bp1 = ax1.boxplot(e20_m, positions=pos, widths=0.48, patch_artist=True, showfliers=False,
                      medianprops=dict(color="black", linewidth=1.8))
    for patch, c in zip(bp1["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for i, (vals, c) in enumerate(zip(e20_m, colors)):
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax1.scatter(np.full(len(vals), i) + jitter, vals, color=c, edgecolor="black", linewidth=0.5, s=22, zorder=4)
    ax1.axhline(r2["no_net_medium"]["cubic6"]["mean_20"], color="#222222", linestyle="--", lw=1.2, label="Cubic-6 FDTD (0.100)")
    ax1.axhline(r2["no_net_medium"]["fcc12"]["mean_20"], color="#666666", linestyle=":", lw=1.2, label="FCC-12 Verlet (0.113)")
    ax1.set_xticks(pos)
    ax1.set_xticklabels(short_labels, fontsize=8.0)
    ax1.set_ylabel("20-step Rollout NRMSE (↓)")
    ax1.set_title("(a) Medium (~1.35k nodes), 20 steps\nSingle-shell tie (p=0.359); beats S>1 (p=6.1e-5)")
    ax1.set_ylim(0, 0.52)
    ax1.legend(frameon=True, loc="upper left", fontsize=7.8)

    # Panel B: Medium 50-step (log scale, 15 paired seeds)
    bp2 = ax2.boxplot(e50_m, positions=pos, widths=0.48, patch_artist=True, showfliers=False,
                      medianprops=dict(color="black", linewidth=1.8))
    for patch, c in zip(bp2["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for i, (vals, c) in enumerate(zip(e50_m, colors)):
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax2.scatter(np.full(len(vals), i) + jitter, vals, color=c, edgecolor="black", linewidth=0.5, s=22, zorder=4)
    ax2.set_yscale("log")
    ax2.axhline(r2["no_net_medium"]["cubic6"]["mean_50"], color="#222222", linestyle="--", lw=1.2, label="Cubic-6 FDTD (0.243)")
    ax2.axhline(2.0, color="#B22222", linestyle="-.", lw=1.2, label="Divergence threshold (2.0)")
    ax2.set_xticks(pos)
    ax2.set_xticklabels(["Cubic-6\n(0/15 div)", "FCC-12\n(0/15 div)", "FCC-18\n(2/15 div)", "Cubic-27\n(10/15 div)"], fontsize=8.0)
    ax2.set_ylabel("50-step Rollout NRMSE (log scale, ↓)")
    ax2.set_title("(b) Medium (~1.35k nodes), 50 steps\nOnly Cubic-Sym6 median beats FDTD (0.204)")
    ax2.legend(frameon=True, loc="upper left", fontsize=7.8)

    # Panel C: Large (~4k nodes, 5 seeds) median + IQR for 20-step and 50-step
    w = 0.34
    med20_l = [get_lrg(m, "e20")["median"] for m in models]
    err20_lo = [get_lrg(m, "e20")["median"] - get_lrg(m, "e20")["q25"] for m in models]
    err20_hi = [get_lrg(m, "e20")["q75"] - get_lrg(m, "e20")["median"] for m in models]

    med50_l = [get_lrg(m, "e50")["median"] for m in models]
    err50_lo = [get_lrg(m, "e50")["median"] - get_lrg(m, "e50")["q25"] for m in models]
    err50_hi = [get_lrg(m, "e50")["q75"] - get_lrg(m, "e50")["median"] for m in models]

    ax3.bar(pos - w / 2, med20_l, w, yerr=[err20_lo, err20_hi], capsize=3, color="#0072B2", alpha=0.88, label="20-step median [IQR]")
    ax3.bar(pos + w / 2, med50_l, w, yerr=[err50_lo, err50_hi], capsize=3, color="#E69F00", alpha=0.88, label="50-step median [IQR]")
    ax3.axhline(r2["no_net_large"]["cubic6"]["mean_20"], color="#0072B2", linestyle="--", lw=1.1, label="Classical 20p (0.042)")
    ax3.axhline(r2["no_net_large"]["cubic6"]["mean_50"], color="#A6611A", linestyle=":", lw=1.3, label="Classical 50p (0.106)")
    ax3.set_xticks(pos)
    ax3.set_xticklabels(["Cubic-6\n(0/5 div)", "FCC-12\n(0/5 div)", "FCC-18\n(0/5 div)", "Cubic-27\n(0/5 div)"], fontsize=8.0)
    ax3.set_ylabel("Rollout NRMSE (↓)")
    ax3.set_title("(c) Large (~4.0k nodes), 5 seeds\nCubic-Sym6 leads at both 20p & 50p")
    ax3.set_ylim(0, 0.44)
    ax3.legend(frameon=True, loc="upper left", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_wave3d_r2_15seeds.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_wave3d_r2_15seeds.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    root = Path(__file__).resolve().parents[1]
    res_dir = root / "results"
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_denoising(res_dir, fig_dir)
    plot_fig2_wave3d(res_dir, fig_dir)
    print("Generated updated R3 fig1_denoising_artifact.{png,pdf} and fig2_wave3d_r2_15seeds.{png,pdf}")


if __name__ == "__main__":
    main()
