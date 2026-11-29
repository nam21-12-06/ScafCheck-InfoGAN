"""Generates and measures controlled latent traversals."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, label as ndlabel
import torch
import yaml


def morphology_properties(density, threshold=0.5):


    rho = np.asarray(density, dtype=np.float64)
    result = {}
    for name, mask in (("solid", rho > threshold), ("pore", rho <= threshold)):
        labels, count = ndlabel(mask)
        sizes = np.bincount(labels.ravel())[1:]
        result[f"{name}_component_count"] = int(count)
        result[f"{name}_largest_cc_fraction"] = float(sizes.max() / mask.sum()) if mask.any() else None
        for axis, direction in ((0, "vertical"), (1, "horizontal")):
            first = labels[0, :] if axis == 0 else labels[:, 0]
            last = labels[-1, :] if axis == 0 else labels[:, -1]
            result[f"{name}_edge_span_{direction}"] = int(bool((set(first) & set(last)) - {0}))
        diameters = np.array([])
        if mask.any() and (~mask).any():
            distance = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
            ridges = mask & (distance >= maximum_filter(distance, size=3))
            diameters = 2 * distance[ridges]
        for stat, percentile in (("median", 50), ("p10", 10), ("p90", 90)):
            result[f"{name}_ridge_diameter_{stat}_px"] = float(np.percentile(diameters, percentile)) if diameters.size else None
    gy, gx = np.gradient(rho)
    tensor = np.array([[np.mean(gx * gx), np.mean(gx * gy)],
                       [np.mean(gx * gy), np.mean(gy * gy)]])
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    energy = float(eigenvalues.sum())
    anisotropy = float((eigenvalues[1] - eigenvalues[0]) / energy) if energy > 1e-12 else None
    result["gradient_tensor_anisotropy"] = anisotropy
    normal = eigenvectors[:, 1]
    result["dominant_tangent_angle_deg"] = float((np.degrees(np.arctan2(normal[1], normal[0])) + 90) % 180) if anisotropy is not None and anisotropy > 1e-6 else None
    eps = float(np.clip(1 - rho.mean(), 1e-3, 1 - 1e-3))
    surface = float(np.abs(np.diff(rho, axis=1)).mean() + np.abs(np.diff(rho, axis=0)).mean() + 1e-4)
    result["surface_area_proxy"] = surface
    result["permeability_kc_proxy"] = eps ** 3 / (surface ** 2 * (1 - eps) ** 2 + 1e-6)
    return result


@torch.no_grad()
def generate_traversal(generator, *, n_steps=7, category=0, seed=42,
                       continuous_base=None, batch_size=8, surrogate=None,
                       surrogate_factors=None, perm_mean=None, perm_std=None,
                       threshold=0.5):
    if n_steps < 2 or batch_size < 1:
        raise ValueError("n_steps must be >= 2 and batch_size must be >= 1")
    if not 0 <= category < generator.c_cat:
        raise ValueError("category is outside the generator's categorical range")
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("threshold must be finite and in (0, 1)")
    if surrogate is not None and (perm_mean is None or perm_std is None
                                 or not math.isfinite(perm_mean)
                                 or not math.isfinite(perm_std) or perm_std <= 0):
        raise ValueError("Surrogate requires finite perm_mean and positive perm_std from its checkpoint")
    device = next(generator.parameters()).device
    base = torch.zeros(generator.c_cont, device=device) if continuous_base is None else torch.as_tensor(
        continuous_base, dtype=torch.float32, device=device)
    if base.shape != (generator.c_cont,) or not torch.isfinite(base).all() or (base.abs() > 1).any():
        raise ValueError("continuous_base must have c_cont finite values in [-1, 1]")
    factors = None
    if surrogate is not None and getattr(surrogate, "n_factors", 0):
        if surrogate_factors is None:
            raise ValueError("Provide fixed surrogate_factors for the conditioned surrogate")
        factors = torch.as_tensor(surrogate_factors, dtype=torch.float32, device=device)
        if factors.shape != (surrogate.n_factors,) or not torch.isfinite(factors).all():
            raise ValueError("surrogate_factors must match surrogate.n_factors and contain finite values")
    rng = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(1, generator.z_dim, generator=rng, device=device)
    values = torch.linspace(-1, 1, n_steps, device=device)
    specs = []
    for dim in range(generator.c_cont):
        for value in values:
            cont = base.clone()
            cont[dim] = value
            specs.append((f"c{dim + 1}", float(value), category, cont))
    for cat in range(generator.c_cat):
        specs.append(("category", float(cat), cat, base.clone()))
    modes = [(model, model.training) for model in (generator, surrogate) if model is not None]
    records = []
    try:
        for model, _ in modes:
            model.eval()
        for start in range(0, len(specs), batch_size):
            chunk = specs[start:start + batch_size]
            cont = torch.stack([s[3] for s in chunk])
            cats = torch.tensor([s[2] for s in chunk], device=device)
            one_hot = torch.nn.functional.one_hot(cats, generator.c_cat).float()
            images = generator(noise.expand(len(chunk), -1), one_hot, cont)
            if (images.ndim != 4 or images.shape[:2] != (len(chunk), 1)
                    or not torch.isfinite(images).all()
                    or images.min() < -1.000001 or images.max() > 1.000001):
                raise ValueError("Generator must return finite (B, 1, H, W) network images in [-1, 1]")
            rho = ((images + 1) / 2).clamp(0, 1)
            porosity_density = 1 - rho.mean(dim=(1, 2, 3))
            porosity_binary = (rho < threshold).float().mean(dim=(1, 2, 3))
            predictions = None
            if surrogate is not None:
                predictions = surrogate(images, factors.expand(len(chunk), -1)) if factors is not None else surrogate(images)
                if predictions.shape != (len(chunk), 2) or not torch.isfinite(predictions).all():
                    raise ValueError("Surrogate must return finite (B, 2) outputs: [-log10(J), K_zscore]")
            for i, (name, value, cat, codes) in enumerate(chunk):
                record = {"seed": seed, "baseline_category": category,
                          "sweep": name, "value": value, "category": cat,
                          "threshold": threshold,
                          "porosity_density": float(porosity_density[i]),
                          "porosity_binary": float(porosity_binary[i]),
                          **{f"c{j + 1}": float(v) for j, v in enumerate(codes)}}
                record.update({f"base_c{j + 1}": float(v) for j, v in enumerate(base)})
                if predictions is not None:
                    record["pred_compliance_neg_log10"] = float(predictions[i, 0])
                    try:
                        record["pred_compliance"] = 10.0 ** (-float(predictions[i, 0]))
                    except OverflowError as exc:
                        raise ValueError("Decoded compliance is outside the finite numeric range") from exc
                    record["pred_permeability_zscore"] = float(predictions[i, 1])
                    record["pred_permeability"] = float(predictions[i, 1]) * perm_std + perm_mean
                    if not all(math.isfinite(record[key]) for key in (
                            "pred_compliance", "pred_permeability")) or record["pred_compliance"] <= 0:
                        raise ValueError("Decoded surrogate predictions are not finite")
                    if factors is not None:
                        record.update({f"factor_{j}": float(v) for j, v in enumerate(factors)})
                record.update(morphology_properties(rho[i, 0].cpu().numpy(), threshold))
                record["density"] = rho[i, 0].cpu()
                records.append(record)
    finally:
        for model, training in modes:
            model.train(training)
    return records


def save_traversal(records, output_dir, overwrite=False):
    from src.xai import check_outputs, save_figure, write_output
    if not records:
        raise ValueError("No traversal records to save")
    out = Path(output_dir).resolve()
    groups = {}
    for record in records:
        groups.setdefault(record["sweep"], []).append(record)
    paths = {("cat" if name == "category" else f"cont_{int(name[1:]) - 1}"):
             out / ("traversal_cat.png" if name == "category"
                    else f"traversal_cont_{int(name[1:]) - 1}.png") for name in groups}
    paths["properties"] = out / "traversal_properties.csv"
    check_outputs(paths.values(), overwrite)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in groups.items():
        key = "cat" if name == "category" else f"cont_{int(name[1:]) - 1}"
        fig, axes = plt.subplots(1, len(rows), squeeze=False,
                                 figsize=(2.4 * len(rows), 3.4), layout="constrained")
        try:
            for ax, row in zip(axes[0], rows):
                ax.imshow(row["density"].numpy(), cmap="gray", vmin=0, vmax=1)
                ax.axis("off")
                title = (f"{name} = {row['value']:.2f}"
                         f"\nPorosity (density) = {row['porosity_density']:.3f}")
                if "pred_compliance" in row:
                    title += (f"\nPred. J = {row['pred_compliance']:.3g}"
                              f"\nPred. K = {row['pred_permeability']:.3g}")
                ax.set_title(title, fontsize=8)
            fig.suptitle(f"Latent traversal | seed={records[0]['seed']} | baseline category={records[0]['baseline_category']}")
            save_figure(fig, paths[key], overwrite, dpi=150, bbox_inches="tight")
        finally:
            plt.close(fig)
    fields = [key for key in records[0] if key != "density"]
    def write_csv(path):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: row[key] for key in fields} for row in records)
    write_output(paths["properties"], write_csv, overwrite)
    return paths


def latent_traversal(generator, output_dir="outputs/traversal", overwrite=False, **kwargs):
    from src.xai import check_outputs, traversal_paths
    check_outputs(traversal_paths(output_dir, generator.c_cont), overwrite)
    records = generate_traversal(generator, **kwargs)
    return {key: str(path) for key, path in save_traversal(records, output_dir, overwrite).items()}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default="checkpoints/b0_baseline/b0_baseline_final.pth")
    parser.add_argument("--config", default="configs/b0_baseline.yaml")
    parser.add_argument("--output_dir", default="outputs/traversal")
    parser.add_argument("--n_steps", type=int, default=7)
    parser.add_argument("--category", type=int, default=0)
    parser.add_argument("--seed", type=int, help="Override data.seed from config (default: 42)")
    parser.add_argument("--continuous_base", type=float, nargs="+")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--surrogate", help="Optional surrogate checkpoint trained with [-log10(J), K_zscore] targets")
    parser.add_argument("--surrogate_factors", type=float, nargs=3,
                        metavar=("VF", "ANGLE_DEG", "WEIGHT"),
                        help="Fixed raw metadata: VF, angle in degrees, weight; finite values required, angle is divided by 45")
    args = parser.parse_args(argv)
    if args.n_steps < 2 or args.batch_size < 1:
        parser.error("--n_steps must be >= 2 and --batch_size must be >= 1")
    if not math.isfinite(args.threshold) or not 0 < args.threshold < 1:
        parser.error("--threshold must be finite and in (0,1)")
    return args, parser


def main():
    import sys
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.models.generator import Generator
    from src.models.surrogate import FEMSurrogate

    args, parser = parse_args()
    device = torch.device(args.device)
    with Path(args.config).open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    mcfg = cfg.get("model", {})
    args.seed = args.seed if args.seed is not None else int(cfg.get("data", {}).get("seed", 42))
    if not 0 <= args.category < mcfg.get("c_cat", 3):
        parser.error("--category must be within the configured categorical range")
    if args.continuous_base is not None and (
            len(args.continuous_base) != mcfg.get("c_cont", 3)
            or any(not math.isfinite(v) or abs(v) > 1 for v in args.continuous_base)):
        parser.error("--continuous_base must have c_cont finite values in [-1,1]")
    from src.xai import check_outputs, traversal_paths
    check_outputs(traversal_paths(args.output_dir, mcfg.get("c_cont", 3)), args.overwrite)
    generator = Generator(z_dim=mcfg.get("z_dim", 64), c_cat=mcfg.get("c_cat", 3),
                          c_cont=mcfg.get("c_cont", 3), base_ch=mcfg.get("g_base_ch", 64),
                          image_size=cfg.get("data", {}).get("image_size", 256)).to(device)
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=True)
    state = checkpoint
    for key in ("g_state_dict", "G_state_dict", "G", "model_state_dict"):
        if key in checkpoint:
            state = checkpoint[key]
            break
    generator.load_state_dict(state, strict=True)
    surrogate = None
    perm_mean = perm_std = None
    factors = None
    if args.surrogate:
        checkpoint = torch.load(args.surrogate, map_location=device, weights_only=True)
        required = ("model_state_dict", "perm_mean", "perm_std", "n_factors")
        if any(key not in checkpoint for key in required):
            parser.error(f"Surrogate checkpoint must contain {required}; target scaling cannot be guessed")
        perm_mean, perm_std = float(checkpoint["perm_mean"]), float(checkpoint["perm_std"])
        n_factors = int(checkpoint["n_factors"])
        if n_factors not in (0, 3):
            parser.error("Supported surrogate metadata layouts: 0 or 3 factors")
        if n_factors == 3:
            if args.surrogate_factors is None:
                parser.error("--surrogate_factors VF ANGLE_DEG WEIGHT is required with this surrogate")
            vf, angle, weight = args.surrogate_factors
            if not all(math.isfinite(v) for v in (vf, angle, weight)):
                parser.error("Surrogate factors must contain finite VF, angle in degrees and weight")
            factors = [vf, angle / 45.0, weight]
        elif args.surrogate_factors is not None:
            parser.error("This surrogate has no metadata inputs")
        state = checkpoint["model_state_dict"]
        surrogate = FEMSurrogate(base_ch=state["backbone.0.weight"].shape[0], n_factors=n_factors).to(device)
        surrogate.load_state_dict(state, strict=True)
    elif args.surrogate_factors is not None:
        parser.error("--surrogate_factors requires --surrogate")
    paths = latent_traversal(
        generator, args.output_dir, overwrite=args.overwrite, n_steps=args.n_steps, category=args.category,
        seed=args.seed, continuous_base=args.continuous_base, batch_size=args.batch_size,
        surrogate=surrogate, surrogate_factors=factors, perm_mean=perm_mean,
        perm_std=perm_std, threshold=args.threshold)
    for path in paths.values():
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
