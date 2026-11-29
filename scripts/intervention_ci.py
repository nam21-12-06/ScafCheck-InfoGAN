"""Bootstraps latent intervention effects and control screens."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROPERTIES = (
    "porosity_density", "solid_ridge_diameter_median_px", "pore_ridge_diameter_median_px",
    "solid_largest_cc_fraction", "pore_largest_cc_fraction", "gradient_tensor_anisotropy",
    "surface_area_proxy", "permeability_kc_proxy", "solid_edge_span_vertical",
)
EFFECT_THRESHOLD_SD = 0.5
CONSISTENCY_THRESHOLD = 0.9


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--measurements", required=True)
    p.add_argument("--output_dir", default=None, help="Default: next to measurements.csv, in intervention_ci/")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def bootstrap_ci(values, n_boot, rng):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None, None, None
    boots = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(1)
    return float(v.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def analyse(rows, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    codes = sorted({r["sweep"] for r in rows})
    props = [p for p in PROPERTIES if p in rows[0]]
    pooled_sd = {p: float(np.std([float(r[p]) for r in rows])) or 1.0 for p in props}
    results = []
    for code in codes:
        by_input = {}
        for r in rows:
            if r["sweep"] == code:
                by_input.setdefault(r["seed"], []).append(r)
        for prop in props:
            rhos, effects = [], []
            for sweep in by_input.values():
                sweep = sorted(sweep, key=lambda r: float(r["value"]))
                x = np.array([float(r["value"]) for r in sweep])
                y = np.array([float(r[prop]) for r in sweep])
                if np.ptp(y) > 1e-12:
                    rhos.append(spearmanr(x, y).statistic)
                else:
                    rhos.append(0.0)
                effects.append((y[-1] - y[0]) / pooled_sd[prop])
            effects = np.asarray(effects)
            rho_m, rho_lo, rho_hi = bootstrap_ci(rhos, n_boot, rng)
            eff_m, eff_lo, eff_hi = bootstrap_ci(effects, n_boot, rng)
            majority = np.sign(eff_m) if eff_m else 1.0
            consistency = float(np.mean(np.sign(effects) == majority)) if effects.size else None
            controls = bool(eff_lo is not None and consistency is not None and consistency >= CONSISTENCY_THRESHOLD
                            and (eff_lo > EFFECT_THRESHOLD_SD or eff_hi < -EFFECT_THRESHOLD_SD))
            results.append({
                "code": code, "property": prop, "n_inputs": len(by_input),
                "spearman_mean": rho_m, "spearman_ci_low": rho_lo, "spearman_ci_high": rho_hi,
                "effect_sd_mean": eff_m, "effect_sd_ci_low": eff_lo, "effect_sd_ci_high": eff_hi,
                "direction_consistency": consistency, "controls": controls,
            })
    return results, codes, props


def write_outputs(results, codes, props, out_dir: Path, source: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "effects_ci.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    lookup = {(r["code"], r["property"]): r for r in results}
    lines = [f"# Latent interventions with 95% bootstrap CI (unit = input seed)", "",
             f"Source: `{source}`. Cell = endpoint effect in pooled SD [95% CI]; "
             f"**bold** = passes the screen (|effect| CI beyond {EFFECT_THRESHOLD_SD} SD and "
             f">= {int(CONSISTENCY_THRESHOLD*100)}% same direction).", "",
             "| code | " + " | ".join(props) + " |", "|---|" + "---:|" * len(props)]
    for code in codes:
        cells = []
        for prop in props:
            r = lookup[(code, prop)]
            cell = f"{r['effect_sd_mean']:+.2f} [{r['effect_sd_ci_low']:+.2f}, {r['effect_sd_ci_high']:+.2f}]"
            cells.append(f"**{cell}**" if r["controls"] else cell)
        lines.append(f"| {code} | " + " | ".join(cells) + " |")
    (out_dir / "effects_ci.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mat = np.array([[lookup[(c, p)]["effect_sd_mean"] for p in props] for c in codes])
    fig, ax = plt.subplots(figsize=(1.3 * len(props) + 2, 0.8 * len(codes) + 2))
    lim = max(1.0, float(np.nanmax(np.abs(mat))))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(props)), [p.replace("_", "\n") for p in props], fontsize=7)
    ax.set_yticks(range(len(codes)), codes)
    for i, c in enumerate(codes):
        for j, p in enumerate(props):
            r = lookup[(c, p)]
            ax.text(j, i, f"{mat[i, j]:+.1f}" + ("*" if r["controls"] else ""), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="endpoint effect (pooled SD)")
    ax.set_title("Code sweeps: effect on measured geometry (* = passes screen)")
    fig.tight_layout()
    fig.savefig(out_dir / "effects_ci.png", dpi=150)
    plt.close(fig)
    print("\n".join(lines))


def main(argv=None):
    args = parse_args(argv)
    src = Path(args.measurements)
    src = src if src.is_absolute() else ROOT / src
    with open(src, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    results, codes, props = analyse(rows, args.n_boot, args.seed)
    out_dir = Path(args.output_dir) if args.output_dir else src.parent / "intervention_ci"
    write_outputs(results, codes, props, out_dir, src.relative_to(ROOT) if src.is_relative_to(ROOT) else src)
    return results


if __name__ == "__main__":
    main()
