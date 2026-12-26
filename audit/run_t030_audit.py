"""Deterministic T-030 QA Audit & SHA-256 Reproducibility Manifest (v1.1.0 Post-R3)."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    pub = root / "publication"
    tex_path = pub / "working_paper.tex"
    bib_path = pub / "references.bib"
    macros_path = pub / "metrics_macros.tex"
    r3_path = root / "results" / "revisor_r3_decisive.json"

    errors = []
    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")
    macros = macros_path.read_text(encoding="utf-8")

    # Gate 1: BibTeX & Citations
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited_raw = re.findall(r"\\cite\{([^}]+)\}", tex)
    cited_keys = {k.strip() for grp in cited_raw for k in grp.split(",")}

    missing_bib = cited_keys - bib_keys
    uncited_bib = bib_keys - cited_keys
    if missing_bib:
        errors.append(f"Missing BibTeX keys: {sorted(missing_bib)}")
    if uncited_bib:
        errors.append(f"Uncited BibTeX entries: {sorted(uncited_bib)}")

    entries = re.split(r"\n(?=@)", bib.strip())
    for ent in entries:
        m = re.match(r"@\w+\{([^,\s]+),", ent)
        if not m:
            continue
        key = m.group(1)
        if ("doi" not in ent.lower()) and ("eprint" not in ent.lower()):
            errors.append(f"BibTeX entry '{key}' lacks doi or eprint identifier")
        if "url" not in ent.lower():
            errors.append(f"BibTeX entry '{key}' lacks url field")

    # Gate 2: SSOT Macros
    defined_macros = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", macros))
    if len(defined_macros) < 80:
        errors.append(f"Too few SSOT macros defined: {len(defined_macros)}")

    # Gate 3: R3 Decisive Invariants
    r3 = json.loads(r3_path.read_text(encoding="utf-8"))
    p_c6_vs_27 = r3["stat_tests_vs_cubic_sym6"]["e20:Cubic-Sym27_vs_Cubic-Sym6"]["p_wilcoxon_paired"]
    p_12_vs_c6 = r3["stat_tests_vs_cubic_sym6"]["e20:FCC-Sym12_vs_Cubic-Sym6"]["p_wilcoxon_paired"]
    if not (p_c6_vs_27 < 1e-3 and p_12_vs_c6 > 0.05):
        errors.append(f"Unexpected R3 invariant: p_c6_vs_27={p_c6_vs_27}, p_12_vs_c6={p_12_vs_c6}")

    # Gate 4: SHA-256 manifest.json
    tracked = [
        "experiments/run_blindaje_gpu.py",
        "experiments/run_revisor_r1_gpu.py",
        "experiments/run_revisor_r2_final.py",
        "experiments/run_revisor_r3_decisive.py",
        "experiments/plot_paper_figures.py",
        "results/blindaje_gpu.json",
        "results/revisor_r1_gpu.json",
        "results/revisor_r2_final.json",
        "results/revisor_r3_decisive.json",
        "results/figures/fig1_denoising_artifact.pdf",
        "results/figures/fig2_wave3d_r2_15seeds.pdf",
        "kb/sources_and_references.yaml",
        "publication/scripts/compute_ssot_metrics.py",
        "publication/metrics_macros.tex",
        "publication/references.bib",
        "publication/working_paper.tex",
        "publication/resumen_ejecutivo_es.md",
    ]
    files_manifest = {}
    for rel in tracked:
        p = root / rel
        if not p.exists():
            errors.append(f"Missing tracked artifact: {rel}")
        else:
            files_manifest[rel] = {
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

    manifest = {
        "study_id": "WP-2026-FCC-01",
        "version": "1.1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "qa_status": "PASS" if not errors else "FAIL",
        "bib_entries": len(bib_keys),
        "cited_keys": len(cited_keys),
        "ssot_macros": len(defined_macros),
        "files": files_manifest,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if errors:
        print("T-030 QA AUDIT FAILED:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    print(f"T-030 QA AUDIT PASS (v1.1.0): {len(bib_keys)} verified citations, {len(defined_macros)} SSOT macros, {len(files_manifest)} SHA-256 artifacts -> manifest.json")


if __name__ == "__main__":
    main()
