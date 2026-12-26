"""Deterministic SSOT metric extractor (T-020, v1.1.0 Post-R3) for FCC-Sym-Research.

Reads verified JSON experiment outputs in results/ (R1, R2, R3, Blindaje) and generates:
  - publication/metrics_macros.tex  (LaTeX SSOT macros, zero hand-typed numbers)
  - publication/summary_metrics.json (consolidated machine-readable SSOT)
"""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    res = root / "results"
    pub = root / "publication"
    pub.mkdir(parents=True, exist_ok=True)

    r1 = json.loads((res / "revisor_r1_gpu.json").read_text(encoding="utf-8"))
    r2 = json.loads((res / "revisor_r2_final.json").read_text(encoding="utf-8"))
    r3 = json.loads((res / "revisor_r3_decisive.json").read_text(encoding="utf-8"))
    bl = json.loads((res / "blindaje_gpu.json").read_text(encoding="utf-8"))

    # Derived counts & ratios
    med_c6_20 = r3["cubic_sym6_medium_15seeds"]["e20"]["median"]
    med_c6_50 = r3["cubic_sym6_medium_15seeds"]["e50"]["median"]
    med_fcc12_20 = r2["medium_15seeds"]["FCC-Sym12"]["e20"]["median"]
    med_fcc12_50 = r2["medium_15seeds"]["FCC-Sym12"]["e50"]["median"]
    med_cub27_20 = r2["medium_15seeds"]["Cubic-Sym27"]["e20"]["median"]
    cl_cub6_20 = r2["no_net_medium"]["cubic6"]["mean_20"]
    cl_cub6_50 = r2["no_net_medium"]["cubic6"]["mean_50"]

    v12_20 = r2["medium_15seeds"]["FCC-Sym12"]["e20"]["values"]
    v12_50 = r2["medium_15seeds"]["FCC-Sym12"]["e50"]["values"]
    vc6_20 = r3["cubic_sym6_medium_15seeds"]["e20"]["values"]
    vc6_50 = r3["cubic_sym6_medium_15seeds"]["e50"]["values"]

    fcc12_beats_fdtd_20 = sum(1 for x in v12_20 if x < cl_cub6_20)
    fcc12_worse_fdtd_50 = sum(1 for x in v12_50 if x > cl_cub6_50)
    fcc12_gt05_50 = sum(1 for x in v12_50 if x > 0.5)
    c6_beats_fdtd_20 = sum(1 for x in vc6_20 if x < cl_cub6_20)
    c6_beats_fdtd_50 = sum(1 for x in vc6_50 if x < cl_cub6_50)

    sd = r3["strict_post_noise_denoise"]
    cfl = r3["cfl_audit_medium"]

    macros = {
        # Parameters & hidden dims (Unified StrictMultiShellWaveNet)
        "ParamsCubicSix": f"{r3['cubic_sym6_config']['params']:,}",
        "HiddenCubicSix": f"{r3['cubic_sym6_config']['hidden']}",
        "ParamsFCCTwelve": f"{r2['configs']['FCC-Sym12']['params']:,}",
        "HiddenFCCTwelve": f"{r2['configs']['FCC-Sym12']['hidden']}",
        "ParamsFCCEighteen": f"{r2['configs']['FCC-Sym18']['params']:,}",
        "HiddenFCCEighteen": f"{r2['configs']['FCC-Sym18']['hidden']}",
        "ParamsCubicTwentySeven": f"{r2['configs']['Cubic-Sym27']['params']:,}",
        "HiddenCubicTwentySeven": f"{r2['configs']['Cubic-Sym27']['hidden']}",
        # Denoising artifact vs STRICT [h, lap_s] post-sampling (R3)
        "PreDenCubic": f"{bl['denoising']['large']['Cubic-Sym27']['nrmse_mean']:.4f}",
        "PreDenFCCOne": f"{bl['denoising']['large']['FCC-Sym12']['nrmse_mean']:.4f}",
        "PreDenFCCTwo": f"{bl['denoising']['large']['FCC-Sym18']['nrmse_mean']:.4f}",
        "PostDenBCC": f"{sd['BCC-Sym8']['mean']:.4f}",
        "PostDenBCCStd": f"{sd['BCC-Sym8']['std']:.4f}",
        "PostDenCubicSix": f"{sd['Cubic-Sym6']['mean']:.4f}",
        "PostDenCubicSixStd": f"{sd['Cubic-Sym6']['std']:.4f}",
        "PostDenFCCTwo": f"{sd['FCC-Sym18']['mean']:.4f}",
        "PostDenFCCTwoStd": f"{sd['FCC-Sym18']['std']:.4f}",
        "PostDenCubic": f"{sd['Cubic-Sym27']['mean']:.4f}",
        "PostDenCubicStd": f"{sd['Cubic-Sym27']['std']:.4f}",
        "PostDenFCCOne": f"{sd['FCC-Sym12']['mean']:.4f}",
        "PostDenFCCOneStd": f"{sd['FCC-Sym12']['std']:.4f}",
        "PostDenEdge": f"{sd['Cubic-Edge12']['mean']:.4f}",
        "PostDenEdgeStd": f"{sd['Cubic-Edge12']['std']:.4f}",
        # Classical integrators
        "ClMedCubTwenty": f"{cl_cub6_20:.4f}",
        "ClMedCubFifty": f"{cl_cub6_50:.4f}",
        "ClMedFCCTwenty": f"{r2['no_net_medium']['fcc12']['mean_20']:.4f}",
        "ClMedFCCFifty": f"{r2['no_net_medium']['fcc12']['mean_50']:.4f}",
        "ClLrgCubTwenty": f"{r2['no_net_large']['cubic6']['mean_20']:.4f}",
        "ClLrgCubFifty": f"{r2['no_net_large']['cubic6']['mean_50']:.4f}",
        "ClLrgFCCTwenty": f"{r2['no_net_large']['fcc12']['mean_20']:.4f}",
        "ClLrgFCCFifty": f"{r2['no_net_large']['fcc12']['mean_50']:.4f}",
        # Wave 3D Medium (15 paired seeds) — ALL 4 MODELS
        "MedCubSixMeanTwenty": f"{r3['cubic_sym6_medium_15seeds']['e20']['mean']:.4f}",
        "MedCubSixStdTwenty": f"{r3['cubic_sym6_medium_15seeds']['e20']['std']:.4f}",
        "MedCubSixMedTwenty": f"{med_c6_20:.4f}",
        "MedCubSixIQRTwe": f"{r3['cubic_sym6_medium_15seeds']['e20']['q25']:.4f}--{r3['cubic_sym6_medium_15seeds']['e20']['q75']:.4f}",
        "MedCubSixMedFifty": f"{med_c6_50:.4f}",
        "MedCubSixIQRFif": f"{r3['cubic_sym6_medium_15seeds']['e50']['q25']:.4f}--{r3['cubic_sym6_medium_15seeds']['e50']['q75']:.4f}",
        "MedCubSixDiv": f"{r3['cubic_sym6_medium_15seeds']['e50']['n_div']}",
        "MedFCCOneMeanTwenty": f"{r2['medium_15seeds']['FCC-Sym12']['e20']['mean']:.4f}",
        "MedFCCOneStdTwenty": f"{r2['medium_15seeds']['FCC-Sym12']['e20']['std']:.4f}",
        "MedFCCOneMedTwenty": f"{med_fcc12_20:.4f}",
        "MedFCCOneIQRTwe": f"{r2['medium_15seeds']['FCC-Sym12']['e20']['q25']:.4f}--{r2['medium_15seeds']['FCC-Sym12']['e20']['q75']:.4f}",
        "MedFCCOneMedFifty": f"{med_fcc12_50:.4f}",
        "MedFCCOneIQRFif": f"{r2['medium_15seeds']['FCC-Sym12']['e50']['q25']:.4f}--{r2['medium_15seeds']['FCC-Sym12']['e50']['q75']:.4f}",
        "MedFCCOneDiv": f"{r2['medium_15seeds']['FCC-Sym12']['e50']['n_div']}",
        "MedFCCTwoMeanTwenty": f"{r2['medium_15seeds']['FCC-Sym18']['e20']['mean']:.4f}",
        "MedFCCTwoStdTwenty": f"{r2['medium_15seeds']['FCC-Sym18']['e20']['std']:.4f}",
        "MedFCCTwoMedTwenty": f"{r2['medium_15seeds']['FCC-Sym18']['e20']['median']:.4f}",
        "MedFCCTwoIQRTwe": f"{r2['medium_15seeds']['FCC-Sym18']['e20']['q25']:.4f}--{r2['medium_15seeds']['FCC-Sym18']['e20']['q75']:.4f}",
        "MedFCCTwoMedFifty": f"{r2['medium_15seeds']['FCC-Sym18']['e50']['median']:.4f}",
        "MedFCCTwoIQRFif": f"{r2['medium_15seeds']['FCC-Sym18']['e50']['q25']:.4f}--{r2['medium_15seeds']['FCC-Sym18']['e50']['q75']:.4f}",
        "MedFCCTwoDiv": f"{r2['medium_15seeds']['FCC-Sym18']['e50']['n_div']}",
        "MedCubMeanTwenty": f"{r2['medium_15seeds']['Cubic-Sym27']['e20']['mean']:.4f}",
        "MedCubStdTwenty": f"{r2['medium_15seeds']['Cubic-Sym27']['e20']['std']:.4f}",
        "MedCubMedTwenty": f"{med_cub27_20:.4f}",
        "MedCubIQRTwe": f"{r2['medium_15seeds']['Cubic-Sym27']['e20']['q25']:.4f}--{r2['medium_15seeds']['Cubic-Sym27']['e20']['q75']:.4f}",
        "MedCubMedFifty": f"{r2['medium_15seeds']['Cubic-Sym27']['e50']['median']:.4f}",
        "MedCubIQRFif": f"{r2['medium_15seeds']['Cubic-Sym27']['e50']['q25']:.4f}--{r2['medium_15seeds']['Cubic-Sym27']['e50']['q75']:.4f}",
        "MedCubDiv": f"{r2['medium_15seeds']['Cubic-Sym27']['e50']['n_div']}",
        # Key statistical tests & honest counts
        "PWilcoxOneVsCubSixTwe": f"{r3['stat_tests_vs_cubic_sym6']['e20:FCC-Sym12_vs_Cubic-Sym6']['p_wilcoxon_paired']:.5f}",
        "PWilcoxOneVsCubSixFif": f"{r3['stat_tests_vs_cubic_sym6']['e50:FCC-Sym12_vs_Cubic-Sym6']['p_wilcoxon_paired']:.5f}",
        "PWilcoxCubSixVsCubTwe": f"{r3['stat_tests_vs_cubic_sym6']['e20:Cubic-Sym27_vs_Cubic-Sym6']['p_wilcoxon_paired']:.5f}",
        "PWilcoxCubSixVsTwoTwe": f"{r3['stat_tests_vs_cubic_sym6']['e20:FCC-Sym18_vs_Cubic-Sym6']['p_wilcoxon_paired']:.5f}",
        "PWilcoxOneVsCubTwe": f"{r2['stat_tests_medium']['e20:FCC-Sym12_vs_Cubic-Sym27']['p_wilcoxon_paired']:.5f}",
        "PWilcoxOneVsTwoTwe": f"{r2['stat_tests_medium']['e20:FCC-Sym18_vs_FCC-Sym12']['p_wilcoxon_paired']:.5f}",
        "FCCBeatsFDTDTwe": f"{fcc12_beats_fdtd_20}",
        "FCCWorseFDTDFif": f"{fcc12_worse_fdtd_50}",
        "FCCGtHalfFif": f"{fcc12_gt05_50}",
        "CubSixBeatsFDTDTwe": f"{c6_beats_fdtd_20}",
        "CubSixBeatsFDTDFif": f"{c6_beats_fdtd_50}",
        # CFL Audit (mean sum(deg_s * k_s), limit <= 2.0)
        "CFLCubSix": f"{cfl['Cubic-Sym6']['mean_sum_deg_k']:.2f}",
        "CFLFCCOne": f"{cfl['FCC-Sym12']['mean_sum_deg_k']:.2f}",
        "CFLFCCTwo": f"{cfl['FCC-Sym18']['mean_sum_deg_k']:.2f}",
        "CFLCubTwSeven": f"{cfl['Cubic-Sym27']['mean_sum_deg_k']:.2f}",
        # Wave 3D Large (5 seeds) — ALL 4 MODELS
        "LrgCubSixMeanTwe": f"{r3['cubic_sym6_large_5seeds']['e20']['mean']:.4f}",
        "LrgCubSixStdTwe": f"{r3['cubic_sym6_large_5seeds']['e20']['std']:.4f}",
        "LrgCubSixMedTwe": f"{r3['cubic_sym6_large_5seeds']['e20']['median']:.4f}",
        "LrgCubSixMedFif": f"{r3['cubic_sym6_large_5seeds']['e50']['median']:.4f}",
        "LrgFCCOneMeanTwe": f"{r2['large_5seeds']['FCC-Sym12']['e20']['mean']:.4f}",
        "LrgFCCOneStdTwe": f"{r2['large_5seeds']['FCC-Sym12']['e20']['std']:.4f}",
        "LrgFCCOneMedTwe": f"{r2['large_5seeds']['FCC-Sym12']['e20']['median']:.4f}",
        "LrgFCCOneMedFif": f"{r2['large_5seeds']['FCC-Sym12']['e50']['median']:.4f}",
        "LrgCubMeanTwe": f"{r2['large_5seeds']['Cubic-Sym27']['e20']['mean']:.4f}",
        "LrgCubStdTwe": f"{r2['large_5seeds']['Cubic-Sym27']['e20']['std']:.4f}",
        "LrgCubMedTwe": f"{r2['large_5seeds']['Cubic-Sym27']['e20']['median']:.4f}",
        "LrgCubMedFif": f"{r2['large_5seeds']['Cubic-Sym27']['e50']['median']:.4f}",
        "LrgFCCTwoMeanTwe": f"{r2['large_5seeds']['FCC-Sym18']['e20']['mean']:.4f}",
        "LrgFCCTwoStdTwe": f"{r2['large_5seeds']['FCC-Sym18']['e20']['std']:.4f}",
        "LrgFCCTwoMedTwe": f"{r2['large_5seeds']['FCC-Sym18']['e20']['median']:.4f}",
        "LrgFCCTwoMedFif": f"{r2['large_5seeds']['FCC-Sym18']['e50']['median']:.4f}",
        # GPU latency & VRAM (RTX 5060 Ti)
        "LatLrgCNN": f"{bl['wave']['large']['CubicCNN3D']['lat_ms']:.2f}",
        "VramLrgCNN": f"{bl['wave']['large']['CubicCNN3D']['vram_mb']:.1f}",
        "LatLrgCub": f"{bl['wave']['large']['Cubic-Sym27']['lat_ms']:.2f}",
        "VramLrgCub": f"{bl['wave']['large']['Cubic-Sym27']['vram_mb']:.1f}",
        "LatLrgFCCOne": f"{bl['wave']['large']['FCC-Sym12']['lat_ms']:.2f}",
        "VramLrgFCCOne": f"{bl['wave']['large']['FCC-Sym12']['vram_mb']:.1f}",
        "LatLrgFCCTwo": f"{bl['wave']['large']['FCC-Sym18']['lat_ms']:.2f}",
        "VramLrgFCCTwo": f"{bl['wave']['large']['FCC-Sym18']['vram_mb']:.1f}",
        "LatMedFCCOne": f"{bl['wave']['medium']['FCC-Sym12']['lat_ms']:.2f}",
        "LatMedCub": f"{bl['wave']['medium']['Cubic-Sym27']['lat_ms']:.2f}",
        "LatMedFCCTwo": f"{bl['wave']['medium']['FCC-Sym18']['lat_ms']:.2f}",
    }

    lines = ["% Auto-generated SSOT metrics v1.1.0 Post-R3 (DO NOT EDIT BY HAND)"]
    for k, v in macros.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (pub / "metrics_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (pub / "summary_metrics.json").write_text(json.dumps(macros, indent=2), encoding="utf-8")
    print(f"Generated {len(macros)} SSOT macros (v1.1.0) -> publication/metrics_macros.tex")


if __name__ == "__main__":
    main()
