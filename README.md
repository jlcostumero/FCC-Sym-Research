# Do FCC Stencils Help? A Controlled Ablation of $O_h$-Equivariant 3D Neural Surrogates

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25669188.svg)](https://doi.org/10.5281/zenodo.25669188)

**Working Paper `WP-2026-FCC-01`** · **DOI (`v1.1.2` PDF + Archive):** [`10.5281/zenodo.25669188`](https://doi.org/10.5281/zenodo.25669188) (`v1.1.1`: [`10.5281/zenodo.25669177`](https://doi.org/10.5281/zenodo.25669177)) · **Author:** José Luis Costumero Burgos ([ORCID 0009-0009-6913-6954](https://orcid.org/0009-0009-6913-6954))  
**Target Categories:** `cs.LG` (cross-list `physics.comp-ph`) · **License:** CC-BY-4.0 (manuscript) / MIT (code) / CC0-1.0 (datasets)

- 📄 **Compiled PDF Preprint:** [`publication/working_paper.pdf`](publication/working_paper.pdf)
- 📝 **LaTeX Source & SSOT Macros:** [`publication/working_paper.tex`](publication/working_paper.tex) · [`publication/metrics_macros.tex`](publication/metrics_macros.tex) · [`publication/references.bib`](publication/references.bib)
- 🇪🇸 **Executive Summary (Spanish):** [`publication/resumen_ejecutivo_es.md`](publication/resumen_ejecutivo_es.md)
- 🔒 **SHA-256 Reproducibility Manifest:** [`manifest.json`](manifest.json)

---

## Key Empirical Findings (v1.1.0 Post-R3, Verified on NVIDIA RTX 5060 Ti)

| Experiment | Main Result | Statistical / Control Verdict |
| :--- | :--- | :--- |
| **3D Denoising** (`~4,000` nodes, 5 seeds, strict `[h, lap_s]`) | Pre-sampling noise creates a spurious **−35%** FCC gain; with post-sampling noise and strict `[h, lap_s]`, **`BCC-Sym8` (`0.1356`)** and **`Cubic-Sym6` (`0.1452`)** both beat `FCC-Sym12` (`0.1553`). | **No FCC gain** in static denoising (methodological artifact exposed). |
| **3D Wave Dynamics — Medium** (`~1,350` nodes, **15 paired seeds**, strict `[h, lap_s]`) | Single-shell **`Cubic-Sym6` (`0.0595` at 20p, `0.2042` at 50p, `0/15` div)** and **`FCC-Sym12` (`0.0686` at 20p, `0.3086` at 50p, `0/15` div)** tie statistically (`p = 0.359` / `0.303`) and dramatically beat multi-shell `FCC-Sym18` (`2/15` div) and `Cubic-Sym27` (`10/15` div, `p = 0.00006`). Only `Cubic-Sym6` beats classical FDTD (`0.2433`) at 50 steps. | **Single-shell width & CFL margin**, not FCC geometry, drives the gain. |
| **3D Wave Dynamics — Large** (`~4,000` nodes, 5 seeds) | **`Cubic-Sym6` (`0.0227` at 20p, `0.0680` at 50p)** beats `FCC-Sym12` (`0.0401`/`0.2022`), `FCC-Sym18`, `Cubic-Sym27`, and classical FDTD (`0.0420`/`0.1055`). | **`Cubic-Sym6` is the overall winner** across both scales. |
| **CFL Spectral Audit** | Gershgorin leapfrog load $\sum d_s k_s$ (limit $\le 2.0$): `Cubic-Sym6` = **`0.70`**, `FCC-Sym12` = `1.44`, `Cubic-Sym27` = `1.64`, `FCC-Sym18` = `1.72`. | Multi-shell stencils sit close to the CFL boundary. |

---

## Repository Structure

```text
FCC-Sym-Research/
├── experiments/
│   ├── run_blindaje_gpu.py          # Initial 5-seed multi-scale GPU benchmark
│   ├── run_revisor_r1_gpu.py        # R1: Post-sampling denoising, BCC-Sym8, Cubic-Edge12, alpha sweep
│   ├── run_revisor_r2_final.py      # R2: 15 paired seeds, strict [h, lap_s] parity, classical FDTD, 50-step rollouts
│   └── plot_paper_figures.py        # Publication-grade 300-DPI PNG + PDF figure generator
├── results/
│   ├── blindaje_gpu.json            # Raw 5-seed multi-scale + latency/VRAM logs
│   ├── revisor_r1_gpu.json          # Raw R1 post-sampling denoising + alpha sweep logs
│   ├── revisor_r2_final.json        # Raw R2 15-seed per-seed logs + Wilcoxon/Welch tests
│   └── figures/                     # fig1_denoising_artifact.{png,pdf}, fig2_wave3d_r2_15seeds.{png,pdf}
├── kb/
│   └── sources_and_references.yaml  # Verified arXiv/DOI bibliography registry
├── publication/
│   ├── scripts/compute_ssot_metrics.py
│   ├── metrics_macros.tex           # Auto-generated SSOT LaTeX macros (81 macros)
│   ├── references.bib               # Verified BibTeX bibliography
│   ├── working_paper.tex            # Official Working Paper LaTeX source
│   ├── working_paper.pdf            # Compiled camera-ready PDF (Tectonic)
│   └── resumen_ejecutivo_es.md      # Spanish executive summary
├── audit/
│   └── run_t030_audit.py            # Deterministic QA audit + SHA-256 manifest generator
├── tareas/                          # Protocol governance (T-000)
├── CITATION.cff                     # Machine-readable citation metadata
├── .zenodo.json                     # Zenodo archive metadata
├── manifest.json                    # SHA-256 integrity hashes of all artifacts
└── LICENSE                          # Multi-license (CC-BY-4.0 / MIT / CC0-1.0)
```

---

## Reproducing All Metrics, Audits, and Figures

```bash
# 1. Regenerate publication figures from verified JSON artifacts
docker run --rm -v "$(pwd):/workspace" -w /workspace octet-scaling-bench:gpu \
  python3 experiments/plot_paper_figures.py

# 2. Regenerate SSOT LaTeX macros and run T-030 QA audit + SHA-256 manifest
docker run --rm -v "$(pwd):/workspace" -w /workspace octet-scaling-bench:gpu \
  bash -c "python3 publication/scripts/compute_ssot_metrics.py && python3 audit/run_t030_audit.py"

# 3. Compile camera-ready PDF with Tectonic
tectonic publication/working_paper.tex
```
