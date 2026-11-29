"""Measures geometry changes under controlled latent-code traversals."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import trange

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.generator import Generator
from src.xai import check_outputs, traversal_paths, write_output
from src.xai.traversal import generate_traversal, save_traversal


def summarize_effects(records):
    properties = ["porosity_density", "porosity_binary", "permeability_kc_proxy",
                  "surface_area_proxy", "gradient_tensor_anisotropy"]
    for phase in ("solid", "pore"):
        properties += [f"{phase}_component_count", f"{phase}_largest_cc_fraction"]
        properties += [f"{phase}_ridge_diameter_{stat}_px" for stat in ("median", "p10", "p90")]
        properties += [f"{phase}_edge_span_{axis}" for axis in ("vertical", "horizontal")]
    groups = {}
    for row in records:
        if row["sweep"] != "category":
            groups.setdefault((row["seed"], row["baseline_category"], row["sweep"]), []).append(row)
    effects = []
    for (seed, category, code), rows in groups.items():
        rows = sorted(rows, key=lambda r: r["value"])
        for prop in properties + ["dominant_tangent_angle_deg"]:
            values = [r.get(prop) for r in rows]
            if any(v is None or not np.isfinite(v) for v in values):
                continue
            y = np.asarray(values, dtype=float)
            angular = prop == "dominant_tangent_angle_deg"
            if angular:
                y = np.degrees(np.unwrap(np.radians(2 * y))) / 2
            delta = np.diff(y)
            correlation = float(np.corrcoef([r["value"] for r in rows], y)[0, 1]) if np.ptp(y) > 1e-10 else None
            effects.append({"seed": seed, "category": category, "code": code,
                            "property": prop, "range": float(np.ptp(y)),
                            "endpoint_change": float(y[-1] - y[0]),
                            "pearson_r": correlation,
                            "monotonic": bool(np.all(delta >= -1e-6) or np.all(delta <= 1e-6))})
    summary = []
    for code, prop in sorted({(e["code"], e["property"]) for e in effects}):
        for category in ["all"] + sorted({e["category"] for e in effects}):
            selected = [e for e in effects if e["code"] == code and e["property"] == prop
                        and (category == "all" or e["category"] == category)]
            if not selected:
                continue
            correlations = [e["pearson_r"] for e in selected if e["pearson_r"] is not None]
            summary.append({"code": code, "category": category, "property": prop,
                            "n_sweeps": len(selected),
                            "range_mean": float(np.mean([e["range"] for e in selected])),
                            "range_min": min(e["range"] for e in selected),
                            "range_max": max(e["range"] for e in selected),
                            "endpoint_change_mean": float(np.mean([e["endpoint_change"] for e in selected])),
                            "pearson_r_mean": float(np.mean(correlations)) if correlations else None,
                            "n_correlations": len(correlations),
                            "monotonic_fraction": float(np.mean([e["monotonic"] for e in selected]))})
    return effects, summary


def save_csv(path, rows, overwrite):
    def writer(target):
        with target.open("w", newline="", encoding="utf-8") as stream:
            output = csv.DictWriter(stream, fieldnames=list(rows[0]))
            output.writeheader()
            output.writerows(rows)
    write_output(path, writer, overwrite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--generator", choices=("raw", "ema"), default="raw",
                        help="Use raw generator or EMA weights from the checkpoint")
    parser.add_argument("--config", default="configs/b0_baseline.yaml")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n_inputs", type=int, default=32)
    parser.add_argument("--n_steps", type=int, default=11)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--base_mode", choices=("zero", "random"), default="zero",
                        help="Fixed background continuous codes per input; zero matches previous sweeps")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.n_inputs < 1 or args.n_steps < 2 or args.batch_size < 1 or not 0 < args.threshold < 1:
        parser.error("Require n_inputs>=1, n_steps>=2, batch_size>=1 and threshold in (0,1)")
    with Path(args.config).open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model_cfg = checkpoint.get("config", cfg)
    m = model_cfg["model"]
    out = Path(args.output_dir)
    destinations = [out / name for name in ("measurements.csv", "effects.csv", "summary.csv", "settings.json")]
    for i in range(args.n_inputs):
        destinations += traversal_paths(out / f"seed_{args.seed+i}", m["c_cont"])
    check_outputs(destinations, args.overwrite)
    generator = Generator(z_dim=m["z_dim"], c_cat=m["c_cat"], c_cont=m["c_cont"],
                          image_size=model_cfg["data"]["image_size"], base_ch=m["g_base_ch"]).to(args.device)
    state = checkpoint
    keys = ("g_ema_state_dict",) if args.generator == "ema" else ("g_state_dict", "G_state_dict", "G", "model_state_dict")
    for key in keys:
        if key in checkpoint:
            state = checkpoint[key]
            break
    else:
        raise ValueError(f"Checkpoint lacks {args.generator} generator weights")
    generator.load_state_dict(state, strict=True)
    all_rows = []
    for i in trange(args.n_inputs, desc="Controlled traversals"):
        seed = args.seed + i
        base = np.random.default_rng(seed).uniform(-1, 1, m["c_cont"]).tolist() if args.base_mode == "random" else None
        rows = generate_traversal(generator, n_steps=args.n_steps, category=i % m["c_cat"],
                                  seed=seed, continuous_base=base, batch_size=args.batch_size,
                                  threshold=args.threshold)
        save_traversal(rows, out / f"seed_{seed}", overwrite=args.overwrite)
        all_rows.extend({k: v for k, v in r.items() if k != "density"} for r in rows)
    effects, summary = summarize_effects(all_rows)
    for name, rows in (("measurements.csv", all_rows), ("effects.csv", effects), ("summary.csv", summary)):
        save_csv(out / name, rows, args.overwrite)
    settings = {**vars(args), "checkpoint_step": checkpoint.get("step"),
                "training_per_dim_weights": checkpoint.get("per_dim_weights"), "model_config": model_cfg,
                "notes": ["No training, Q recovery or surrogate inference. Categories cycle by input index.",
                          "Morphology units are pixels; KC is an uncalibrated density-gradient proxy.",
                          "Angles are image-coordinate tangents modulo 180; sweep effects unwrap doubled angles.",
                          "Ranges use property-specific units and cannot rank different properties directly.",
                          "Constant trajectories count as monotonic; inspect range and correlation coverage.",
                          "No automatic semantic assignment or independence claim. Correlations are descriptive."]}
    write_output(out / "settings.json", lambda p: p.write_text(json.dumps(settings, indent=2), encoding="utf-8"), args.overwrite)
    print(f"Saved measurements, effects and summary to {out.resolve()}")


if __name__ == "__main__":
    main()
