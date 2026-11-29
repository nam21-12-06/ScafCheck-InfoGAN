"""Builds the frozen manuscript evidence bundle."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifact"
RUNS = ("b0_baseline", "c2_recovery_w141", "exp_align_c1_porosity")
LABEL = {"b0_baseline": "B0", "c2_recovery_w141": "B0+w_c2=4", "exp_align_c1_porosity": "B0+porosity align."}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_map() -> dict[str, Path]:

    m = {"results/connectivity_fidelity/report.json": ROOT / "outputs/connectivity_fidelity/report.json",
         "results/surrogate_baselines/report.json": ROOT / "outputs/surrogate_baselines/report.json",
         "results/surrogate_baselines/report.md": ROOT / "outputs/surrogate_baselines/report.md"}
    for run in RUNS:
        for name in ("metrics.json", "per_sample.csv", "real_reference.csv", "latents.npz", "fake_grid.png"):
            m[f"results/generation/{run}/{name}"] = ROOT / "outputs" / run / "eval_ci/test" / name
        cm = ROOT / "outputs" / run / "code_meaning_random"
        for name in ("measurements.csv", "settings.json"):
            m[f"results/interventions/{run}/{name}"] = cm / name
        for name in ("effects_ci.csv", "effects_ci.md", "effects_ci.png"):
            m[f"results/interventions/{run}/{name}"] = cm / "intervention_ci" / name
    for p in sorted((ROOT / "paper/generated").glob("*.tex")) + sorted((ROOT / "paper/figures").glob("*.pdf")):
        m[f"manuscript/{p.parent.name}/{p.name}"] = p
    for name in ("main.tex", "references.bib", "main.bbl", "main.pdf"):
        m[f"manuscript/{name}"] = ROOT / "paper" / name
    for name in ("b0_baseline.yaml", "exp_align_c1_porosity.yaml", "exp_align_geometry.yaml",
                 "exp_geometry_reference_recipe.yaml"):
        m[f"configs/{name}"] = ROOT / "configs" / name
    return m


def load(rel: str):
    path = OUT / rel
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with open(path, newline="", encoding="utf-8") as fh:
        return {(r["code"], r["property"]): r for r in csv.DictReader(fh)}


def get(obj, keys):
    for k in keys:
        obj = obj[k]
    return obj


def claims() -> list[tuple[str, str, str, str]]:

    conn = "results/connectivity_fidelity/report.json"
    sur = "results/surrogate_baselines/report.json"
    rows = []

    def add(text, rel, keys, fmt="{:.3f}"):
        v = get(load(rel), keys)
        rows.append((text, fmt.format(v) if not isinstance(v, str) else v, rel, " / ".join(map(str, keys))))

    add("Legacy L_conn vs hard disconnected fraction, Pearson r", conn, ["modes", "legacy", "connectivity_pearson_vs_hard"], "{:.2f}")
    add("Strict L_conn vs hard disconnected fraction, Pearson r", conn, ["modes", "strict", "connectivity_pearson_vs_hard"], "{:.2f}")
    add("Strict L_conn MAE to hard fraction", conn, ["modes", "strict", "connectivity_mae_vs_hard"])
    add("Legacy L_dir mean on real images", conn, ["modes", "legacy", "directional_loss_mean"])
    add("L_dir intact strut, legacy", conn, ["synthetic", "intact_vertical_strut", "directional_legacy"], "{:.2f}")
    add("L_dir strut cut by 1 px, strict", conn, ["synthetic", "strut_with_1px_cut", "directional_strict"], "{:.2f}")
    add("Real images: mean hard disconnected fraction", conn, ["hard_disconnected_fraction_mean"])
    for run in RUNS:
        g = f"results/generation/{run}/metrics.json"
        lab = LABEL[run]
        add(f"{lab}: valid (strict) rate", g, ["fake", "validity_strict", "mean"])
        add(f"{lab}: valid CI low", g, ["fake", "validity_strict", "ci_low"])
        add(f"{lab}: valid CI high", g, ["fake", "validity_strict", "ci_high"])
        add(f"{lab}: valid and both spans", g, ["fake", "physical_proxy_valid", "mean"])
        add(f"{lab}: pore span", g, ["fake", "pore_span_axis1", "mean"])
        add(f"{lab}: Q-MIG", g, ["q_recovery", "q_mig"])
        add(f"{lab}: Q recovery R^2 c3", g, ["q_recovery", "cont_recovery_r2", 2])
        add(f"{lab}: Q recovery R^2 c2", g, ["q_recovery", "cont_recovery_r2", 1])
        add(f"{lab}: near-copy share (IoU>=0.9)", g, ["memorisation", "fake_vs_gan_train", "fraction_iou_to_nearest_at_least_0.90"])
    b0 = "results/generation/b0_baseline/metrics.json"
    add("B0: distinct training images matched by copies", b0, ["memorisation", "fake_vs_gan_train", "distinct_training_images_matched"], "{}")
    add("Novelty baseline near-copy share", b0, ["memorisation", "real_reference_vs_gan_train_other_geometry_groups", "fraction_iou_to_nearest_at_least_0.90"])
    add("B0: unique at 1% pixel difference", b0, ["diversity", "unique_topology_pixel_1pct"])
    add("B0: unique at IoU 0.92 (percent)", b0, ["diversity", "unique_topology_iou_0.92_percent"], "{:.1f}")
    add("Real test images in GAN training set", b0, ["reference", "reference_images_in_gan_training_set"], "{}")
    add("Real test validity", b0, ["real_reference", "validity_strict", "mean"])
    for run, code, prop in (("b0_baseline", "c3", "porosity_density"), ("b0_baseline", "c3", "solid_ridge_diameter_median_px"),
                            ("b0_baseline", "c3", "permeability_kc_proxy"), ("c2_recovery_w141", "c1", "porosity_density"),
                            ("c2_recovery_w141", "c2", "porosity_density"), ("c2_recovery_w141", "c3", "porosity_density"),
                            ("exp_align_c1_porosity", "c1", "porosity_density"), ("exp_align_c1_porosity", "c3", "porosity_density")):
        rel = f"results/interventions/{run}/effects_ci.csv"
        r = load(rel)[(code, prop)]
        rows.append((f"{LABEL[run]}: effect of {code} on {prop} (pooled SD); controls={r['controls']}",
                     f"{float(r['effect_sd_mean']):+.2f}", rel, f"code={code}, property={prop}, effect_sd_mean"))
    q, cg, cr = "metadata_quadratic", "checkpoints/surrogate_geometry_grouped_normfix.pth", "checkpoints/surrogate.pth"
    add("Metadata quadratic, test R^2", sur, ["splits", "test", "baselines", q, "compliance_log", "r2"], "{:.2f}")
    add("Metadata quadratic, test median physical error", sur, ["splits", "test", "baselines", q, "compliance_physical_rel_error", "median"])
    add("Group-split CNN, test R^2", sur, ["splits", "test", "checkpoints", cg, "compliance_log", "r2"], "{:.2f}")
    add("Group-split CNN, test median physical error", sur, ["splits", "test", "checkpoints", cg, "compliance_physical_rel_error", "median"])
    add("Row-split CNN, test R^2", sur, ["splits", "test", "checkpoints", cr, "compliance_log", "r2"], "{:.2f}")
    add("Row-split CNN, test R^2 with permuted images", sur, ["splits", "test", "checkpoints", cr, "image_permutation_compliance_r2", "mean"], "{:.2f}")
    return rows


def environment() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ("torch", "torchvision", "numpy", "scipy"):
        try:
            env[mod] = __import__(mod).__version__
        except ImportError:
            env[mod] = None
    try:
        env["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                         text=True, check=True).stdout.strip()
        env["git_dirty"] = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                                               text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        env["git_head"] = None
    return env


def main():
    mapping = copy_map()
    missing = [str(src.relative_to(ROOT)) for src in mapping.values() if not src.exists()]
    if missing:
        sys.exit("missing source files:\n  " + "\n  ".join(missing))
    for managed in ("manuscript", "paper", "results", "configs"):
        shutil.rmtree(OUT / managed, ignore_errors=True)
    for rel, src in mapping.items():
        dst = OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    checkpoints = {}
    for run in RUNS:
        m = load(f"results/generation/{run}/metrics.json")
        checkpoints[m["checkpoint"]] = {"sha256": m["checkpoint_sha256"], "step": m["checkpoint_step"]}
    for path, entry in load("results/surrogate_baselines/report.json")["splits"]["test"]["checkpoints"].items():
        checkpoints[path] = {"sha256": entry["sha256"]}
    data = {p: sha256(ROOT / p) for p in ("data/canonical_dataset/labels_kc.csv",
                                          "data/canonical_dataset/splits_geometry_v1.json",
                                          "data/canonical_dataset/manifest.json")}
    manifest = {
        "built": date.today().isoformat(),
        "environment": environment(),
        "latent_tuple_sha256": load("results/generation/b0_baseline/metrics.json")["latents"]["sha256"],
        "checkpoints_not_included": checkpoints,
        "data": data,
        "files": {rel: sha256(OUT / rel) for rel in sorted(mapping)},
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    lines = ["# Claim ledger", "",
             "Every number below is read from the file in this folder by `scripts/build_artifact.py`.",
             "Rates are fractions (0.928 = 92.8%). A mismatch with `manuscript/main.tex` is a paper error.", "",
             "| Statement in the paper | Value | Source | Key |", "|---|---:|---|---|"]
    lines += [f"| {t} | {v} | `{s}` | {k} |" for t, v, s, k in claims()]
    (OUT / "CLAIMS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"artifact: {len(mapping)} files, {len(claims())} claims -> {OUT}")


if __name__ == "__main__":
    main()
